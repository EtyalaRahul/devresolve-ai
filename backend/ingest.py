import os
import hashlib
import requests

from dotenv import load_dotenv
from langchain_core.documents import Document
from langchain_text_splitters import RecursiveCharacterTextSplitter
from rag import vector_store

load_dotenv()

# 1. Configure documentation repositories

REPOSITORIES = [
    {
        "technology": "FastAPI",
        "repo": "fastapi/fastapi",
        "folder": "docs/en/docs/",
        "limit": 50
    },
    {
        "technology": "Docker",
        "repo": "docker/docs",
        "folder": "content/",
        "limit": 50
    },
    {
        "technology": "Python",
        "repo": "python/cpython",
        "folder": "Doc/",
        "limit": 30
    },
    {
        "technology": "SQLAlchemy",
        "repo": "sqlalchemy/sqlalchemy",
        "folder": "doc/build/",
        "limit": 30
    },
    {
        "technology": "GitHub Actions",
        "repo": "github/docs",
        "folder": "content/actions/",
        "limit": 30
    },
    {
        "technology": "Streamlit",
        "repo": "streamlit/docs",
        "folder": "content/",
        "limit": 30
    },
    {
        "technology": "uv",
        "repo": "astral-sh/uv",
        "folder": "docs/",
        "limit": 20
    },
    {
        "technology": "LangChain",
        "repo": "langchain-ai/docs",
        "folder": "src/",
        "limit": 40
    }
]

EXTENSIONS = (".md", ".mdx", ".rst")

session = requests.Session()

github_token = os.getenv("GITHUB_TOKEN")

if github_token:
    session.headers.update({
        "Authorization": f"Bearer {github_token}"
    })


# 2. Discover documentation files

def get_repository_files(config):

    repo = config["repo"]

    repo_url = f"https://api.github.com/repos/{repo}"

    response = session.get(repo_url, timeout=30)
    response.raise_for_status()

    repo_info = response.json()

    branch = repo_info["default_branch"]

    license_info = repo_info.get("license") or {}
    license_name = license_info.get("spdx_id", "Unknown")

    tree_url = (
        f"https://api.github.com/repos/{repo}"
        f"/git/trees/{branch}?recursive=1"
    )

    response = session.get(tree_url, timeout=60)
    response.raise_for_status()

    data = response.json()

    if data.get("truncated"):
        print(f"Warning: incomplete file tree for {repo}")

    files = []

    for item in data.get("tree", []):

        path = item["path"]

        if (
            item["type"] == "blob"
            and path.startswith(config["folder"])
            and path.endswith(EXTENSIONS)
            and item.get("size", 0) < 100_000
        ):
            files.append(path)

    # Prioritize troubleshooting and practical guides

    keywords = [
        "error",
        "troubleshoot",
        "debug",
        "tutorial",
        "guide",
        "docker",
        "deploy",
        "install",
        "exception",
        "quickstart"
    ]

    def priority(path):
        return sum(
            keyword in path.lower()
            for keyword in keywords
        )

    files.sort(key=priority, reverse=True)

    return files[:config["limit"]], branch, license_name


# 3. Download documentation

def load_documents(config):

    documents = []

    repo = config["repo"]
    technology = config["technology"]

    files, branch, license_name = get_repository_files(config)

    print(f"\nTechnology: {technology}")
    print(f"Selected files: {len(files)}")
    print(f"Repository license: {license_name}")

    for path in files:

        raw_url = (
            f"https://raw.githubusercontent.com/"
            f"{repo}/{branch}/{path}"
        )

        source_url = (
            f"https://github.com/{repo}"
            f"/blob/{branch}/{path}"
        )

        try:

            response = requests.get(
                raw_url,
                timeout=30
            )

            response.raise_for_status()

            text = response.text.strip()

            if not text:
                continue

            document = Document(
                page_content=text,
                metadata={
                    "technology": technology,
                    "repository": repo,
                    "filename": path,
                    "source": source_url,
                    "license": license_name
                }
            )

            documents.append(document)

            print(f"Loaded: {path}")

        except requests.RequestException as e:

            print(f"Failed: {path} - {e}")

    return documents


# 4. Split documents

def split_documents(documents):

    splitter = RecursiveCharacterTextSplitter(
        chunk_size=1000,
        chunk_overlap=200
    )

    return splitter.split_documents(documents)


# 5. Generate unique vector IDs

def generate_id(chunk):

    content = (
        chunk.metadata["repository"]
        + chunk.metadata["filename"]
        + chunk.page_content
    )

    return hashlib.sha256(
        content.encode("utf-8")
    ).hexdigest()


# 6. Upload documents in batches

def upload_documents(chunks):

    batch_size = 64

    # Remove identical chunks

    unique_chunks = {
        generate_id(chunk): chunk
        for chunk in chunks
    }

    ids = list(unique_chunks.keys())
    chunks = list(unique_chunks.values())

    for i in range(0, len(chunks), batch_size):

        batch = chunks[i:i + batch_size]

        batch_ids = ids[i:i + batch_size]

        vector_store.add_documents(
            documents=batch,
            ids=batch_ids
        )

        print(
            f"Uploaded "
            f"{min(i + batch_size, len(chunks))}"
            f"/{len(chunks)} chunks"
        )


# 7. Main ingestion pipeline

def ingest():

    total_documents = 0
    total_chunks = 0

    for config in REPOSITORIES:

        try:

            documents = load_documents(config)

            if not documents:
                print("No documents found. Skipping.")
                continue

            chunks = split_documents(documents)

            print(f"Generated chunks: {len(chunks)}")

            upload_documents(chunks)

            total_documents += len(documents)
            total_chunks += len(chunks)

        except Exception as e:

            print(
                f"Failed to ingest "
                f"{config['technology']}: {e}"
            )

    print("\n" + "=" * 50)
    print("INGESTION SUMMARY")
    print("=" * 50)

    print("Documents processed:", total_documents)
    print("Chunks processed:", total_chunks)


if __name__ == "__main__":
    ingest()