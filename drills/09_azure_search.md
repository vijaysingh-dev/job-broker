# D-09: Azure AI Search with ACL and reranker (paper exercise)

SDK: `azure-search-documents` (11.6+). This hasn't been run, because there's no service to run it against.
Check parameter names against the docs if anything errors.

## 1. Index definition

```python
from azure.core.credentials import AzureKeyCredential
from azure.search.documents.indexes import SearchIndexClient
from azure.search.documents.indexes.models import (
    HnswAlgorithmConfiguration,
    SearchableField,
    SearchField,
    SearchFieldDataType,
    SearchIndex,
    SemanticConfiguration,
    SemanticField,
    SemanticPrioritizedFields,
    SemanticSearch,
    SimpleField,
    VectorSearch,
    VectorSearchProfile,
)

INDEX = "sentinel-chunks"
DIM = 3072  # text-embedding-3-large; Azure AI Search accepts this many dimensions (pgvector's HNSW index doesn't)

fields = [
    SimpleField(name="id", type=SearchFieldDataType.String, key=True),
    SearchableField(name="title", type=SearchFieldDataType.String),
    SearchableField(name="content", type=SearchFieldDataType.String, analyzer_name="en.microsoft"),
    SimpleField(name="source", type=SearchFieldDataType.String, filterable=True, facetable=True),
    SimpleField(
        name="groups",
        type=SearchFieldDataType.Collection(SearchFieldDataType.String),
        filterable=True,          # needed for the ACL filter
    ),
    SearchField(
        name="embedding",
        type=SearchFieldDataType.Collection(SearchFieldDataType.Single),
        searchable=True,
        vector_search_dimensions=DIM,
        vector_search_profile_name="hnsw-profile",
        stored=False,             # never returned to clients, so don't store a retrievable copy
    ),
]

vector_search = VectorSearch(
    algorithms=[HnswAlgorithmConfiguration(name="hnsw")],   # cosine is the default metric
    profiles=[VectorSearchProfile(name="hnsw-profile", algorithm_configuration_name="hnsw")],
)

semantic_search = SemanticSearch(
    default_configuration_name="default",
    configurations=[
        SemanticConfiguration(
            name="default",
            prioritized_fields=SemanticPrioritizedFields(
                title_field=SemanticField(field_name="title"),
                content_fields=[SemanticField(field_name="content")],
            ),
        )
    ],
)

index_client = SearchIndexClient(endpoint, AzureKeyCredential(admin_key))   # or DefaultAzureCredential()
index_client.create_or_update_index(
    SearchIndex(name=INDEX, fields=fields, vector_search=vector_search, semantic_search=semantic_search)
)
```

The same thing as REST JSON, which is what the portal shows:

```json
{
  "name": "sentinel-chunks",
  "fields": [
    {"name": "id", "type": "Edm.String", "key": true},
    {"name": "title", "type": "Edm.String", "searchable": true},
    {"name": "content", "type": "Edm.String", "searchable": true, "analyzer": "en.microsoft"},
    {"name": "source", "type": "Edm.String", "filterable": true, "facetable": true},
    {"name": "groups", "type": "Collection(Edm.String)", "filterable": true},
    {"name": "embedding", "type": "Collection(Edm.Single)", "searchable": true, "stored": false,
     "dimensions": 3072, "vectorSearchProfile": "hnsw-profile"}
  ],
  "vectorSearch": {
    "algorithms": [{"name": "hnsw", "kind": "hnsw", "hnswParameters": {"metric": "cosine", "m": 4, "efConstruction": 400}}],
    "profiles": [{"name": "hnsw-profile", "algorithm": "hnsw"}]
  },
  "semantic": {
    "defaultConfiguration": "default",
    "configurations": [{
      "name": "default",
      "prioritizedFields": {"titleField": {"fieldName": "title"}, "prioritizedContentFields": [{"fieldName": "content"}]}
    }]
  }
}
```

## 2. Upload (merge or upload, in batches)

```python
from azure.search.documents import SearchClient

search_client = SearchClient(endpoint, INDEX, AzureKeyCredential(admin_key))


def upload(chunks: list[dict], embed_batch, batch_size: int = 100) -> None:
    for start in range(0, len(chunks), batch_size):
        batch = chunks[start : start + batch_size]
        vectors = embed_batch([c["content"] for c in batch])
        documents = [{**c, "embedding": v} for c, v in zip(batch, vectors)]
        results = search_client.merge_or_upload_documents(documents=documents)
        failed = [r.key for r in results if not r.succeeded]
        if failed:
            raise RuntimeError(f"upload failed for {failed}")
```

`merge_or_upload` makes a re-run idempotent: an existing key is updated and a missing key is inserted. For very
large loads, `SearchIndexingBufferedSender` batches and retries for you. Keys may only contain letters, digits,
`_`, `-` and `=`, so base64-encode file paths used as ids.

## 3. Hybrid query with the ACL filter and the semantic reranker

```python
from azure.search.documents.models import VectorizedQuery


def acl_filter(groups: list[str]) -> str:
    escaped = ",".join(g.replace("'", "''") for g in groups)          # OData escapes ' by doubling it
    return f"groups/any(g: search.in(g, '{escaped}', ','))"


def search(query: str, groups: list[str], embed_batch, top: int = 5):
    vector = embed_batch([query])[0]
    results = search_client.search(
        search_text=query,                                            # BM25 side of the hybrid query
        vector_queries=[VectorizedQuery(vector=vector, k_nearest_neighbors=50, fields="embedding")],
        filter=acl_filter(groups),
        vector_filter_mode="preFilter",
        query_type="semantic",
        semantic_configuration_name="default",
        top=top,                                                      # 50 candidates in, top 5 out after reranking
        select=["id", "title", "source", "content"],
    )
    hits = []
    for r in results:
        hits.append(r)
        print(f"rrf={r['@search.score']:.4f}  rerank={r['@search.reranker_score']:.2f}  {r['id']}  {r['source']}")
    return hits
```

The hand-written filter for "the user's groups include any of these": `groups/any(g: search.in(g, 'eng,hr', ','))`.
`search.in` is the fast form. A chain of `g eq 'eng' or g eq 'hr'` works too, but gets slow with many groups.

## 4. The two-sentence answers

**When the filter is applied, and what that means for recall.** With `preFilter` (the default in recent API
versions) the filter runs inside the HNSW search, so k nearest neighbours are found among the documents the user
may see, and a selective ACL doesn't cost recall. With `postFilter` the k nearest neighbours are found first and
then filtered, so a user who can see 1% of the corpus may get back far fewer than k results, or none. Keyword
(BM25) results are always filtered before scoring.

**What the reranker score range means, and why set a minimum.** The semantic reranker gives each of the top 50
results a score from 0 to 4 (4 = highly relevant, about 2 = partly relevant, below 1 = probably irrelevant).
Unlike the RRF `@search.score` of a hybrid query, which only works for ordering within one query, it's comparable
across queries. That makes it the score to threshold on, for example "drop hits below 1.5, and answer 'I don't
know' when nothing is left". Tune the cut-off on labelled queries.

## 5. Extra points to raise

- **Security trimming is your job.** Azure AI Search has no per-document permissions of its own in the classic
  model. Your API must build the filter from the user's verified token claims, never from request input.
  Document-level access control with Entra ID ACLs exists as a newer (preview) feature.
- **Group changes:** when someone's group membership changes, nothing needs re-indexing, because the filter is
  built from the current groups at query time. When a *document's* ACL changes, you `merge` the new `groups` value.
- **Integrated vectorization:** a vectorizer on the profile, pointing at your Azure OpenAI deployment, lets you
  send `VectorizableTextQuery(text=...)` instead of embedding the query yourself.
- **Cost and limits:** the semantic ranker is billed per query and only sees the first ~2,000 tokens of each
  document's prioritized fields. Keep chunks short and put the title in.
