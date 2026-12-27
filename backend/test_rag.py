from rag import retrieve_documents

query = input("Enter your question: ")

documents = retrieve_documents(query)

for i, doc in enumerate(documents, start=1):

    print(f"\nDocument {i}")
    print("-" * 50)

    print(doc.page_content)

    print("\nSource:", doc.metadata.get("source"))