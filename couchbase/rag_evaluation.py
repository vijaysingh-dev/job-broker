import argparse
import json
import os
from pathlib import Path

import nest_asyncio
from corpus import load_chunks
from create_dataset import example_questions, ground_truth_answers
from dotenv import load_dotenv
from langchain_core.output_parsers import StrOutputParser
from langchain_core.prompts import ChatPromptTemplate
from langchain_core.runnables import RunnablePassthrough
from langchain_core.vectorstores import InMemoryVectorStore
from langchain_openai import ChatOpenAI, OpenAIEmbeddings
from tqdm import tqdm


def get_vector_store(_embedding) -> InMemoryVectorStore:
    """Embed the cached Couchbase docs corpus into an in-memory vector store"""
    chunks = load_chunks()
    print(f"Embedding {len(chunks)} chunks into the in-memory vector store")
    return InMemoryVectorStore.from_documents(chunks, _embedding)


def format_docs(docs):
    return "\n\n".join(doc.page_content for doc in docs)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description="RAG evaluation with ragas over an in-memory vector store")
    parser.add_argument(
        "--limit", type=int, default=None, help="only use the first N questions (e.g. 1 for a cheap test)"
    )
    parser.add_argument(
        "--generate-answers",
        action="store_true",
        help="generate fresh answers for the first --limit questions instead of reusing the ones "
        "saved in rag_results.json (by default saved answers are reused and only missing ones generated)",
    )
    args = parser.parse_args()

    # ragas calls nest_asyncio.apply() when it is imported (meant for Jupyter). On Python 3.14
    # the patched event loop breaks asyncio.timeout(), so every metric fails with
    # "Timeout should be used inside a task" and all scores are NaN. A plain script doesn't
    # need it: make apply() a no-op, then import ragas. The imports stay here, after the
    # patch, so import sorting can't move them above it.
    nest_asyncio.apply = lambda *args, **kwargs: None
    from ragas import EvaluationDataset, evaluate
    from ragas.metrics import (
        answer_correctness,
        answer_relevancy,
        answer_similarity,
        context_precision,
        context_recall,
        faithfulness,
    )

    # Load environment variables (OPENAI_API_KEY is read by the OpenAI clients)
    load_dotenv()
    EMBEDDING_MODEL = os.getenv("EMBEDDING_MODEL", "text-embedding-3-small")
    OUT_DIR = Path(__file__).parent

    embeddings = OpenAIEmbeddings(model=EMBEDDING_MODEL)

    # Build the in-memory vector store from the cached docs corpus
    vector_store = get_vector_store(embeddings)

    # Fetch documents from the vector store
    retriever = vector_store.as_retriever()

    system_prompt = """You are a chatbot that can answer questions related to Couchbase. Remember that you can only reply to questions related to Couchbase or Couchbase SDKs and follow this strictly. If the user question is not related to couchbase, simply return "I am sorry, I am afraid I can't answer that".
        If you cannot answer based on the context provided, respond with a generic answer.
        Answer the question as truthfully as possible using the context below:
        {context}"""

    qa_prompt = ChatPromptTemplate.from_messages(
        [
            ("system", system_prompt),
            ("human", "{input}"),
        ]
    )

    # Use OpenAI GPT-4o as the LLM for the RAG
    llm = ChatOpenAI(temperature=0, model="gpt-4o")

    # Retrieve docs, stuff them into the prompt, and return both the answer and the
    # retrieved docs (same output shape as create_retrieval_chain, which fails to
    # import on Python 3.14 with langchain 0.3)
    question_answer_chain = (
        RunnablePassthrough.assign(context=lambda x: format_docs(x["context"])) | qa_prompt | llm | StrOutputParser()
    )
    rag_chain = RunnablePassthrough.assign(context=(lambda x: x["input"]) | retriever).assign(
        answer=question_answer_chain
    )

    results_path = OUT_DIR / "rag_results.json"
    # By default the saved answers in rag_results.json are reused and only the questions after
    # them (up to --limit) go through the RAG pipeline. With --generate-answers, the first
    # --limit questions are all answered fresh.
    saved = []
    if results_path.exists():
        saved = json.loads(results_path.read_text(encoding="utf-8"))
    keep = [] if args.generate_answers else saved
    if keep:
        print(f"Reusing {len(keep[: args.limit])} saved answers from {results_path}")
    rows = keep[: args.limit]

    pending = list(zip(example_questions, ground_truth_answers))[len(keep) : args.limit]
    if pending:
        # Running the RAG pipeline on the questions to (re)answer
        print(f"Generating {len(pending)} answers using RAG pipeline")
        new_rows = []
        for question, reference in tqdm(pending):
            response = rag_chain.invoke({"input": question})
            new_rows.append(
                {
                    "user_input": question,
                    "response": response["answer"],
                    "retrieved_contexts": [doc.page_content for doc in response["context"]],
                    "reference": reference,
                }
            )
        rows += new_rows
        # Save the answers (JSON keeps the context lists intact) so evaluation can be re-run
        # cheaply. Fresh answers replace saved ones for the same questions; saved answers for
        # questions beyond them are kept, not dropped.
        merged = keep + new_rows + saved[len(keep) + len(new_rows) :]
        results_path.write_text(json.dumps(merged, indent=2, ensure_ascii=False), encoding="utf-8")

    # ragas' own dataset type (HF datasets.Dataset can't pickle on Python 3.14)
    dataset = EvaluationDataset.from_list(rows)

    result = evaluate(
        dataset,
        metrics=[
            context_precision,
            faithfulness,
            answer_relevancy,
            context_recall,
            answer_similarity,
            answer_correctness,
        ],
    )

    df = result.to_pandas()
    print(df.head())

    # Save evaluation results
    df.to_csv(OUT_DIR / "evaluation_results.csv")

    print("\nMean scores:")
    print(df.select_dtypes("number").mean().round(3).to_string())
