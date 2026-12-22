from src.vectorstore.indexer import rebuild_index


def main():
    rebuild_index(reset=True)


if __name__ == "__main__":
    main()