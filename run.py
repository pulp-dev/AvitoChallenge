"""Запуск финального решения от начала до конца: строит индекс и пишет answer.csv."""

from avito_search import Config, Dataset, SearchPipeline


def main():
    cfg = Config()
    data = Dataset(cfg.data_dir)

    print("этап 1: индексация корпуса")
    pipeline = SearchPipeline(cfg).fit(data.articles())

    print("этап 2: поиск, реранк и запись answer.csv")
    query_ids, queries = data.test()
    pipeline.make_submission(query_ids, queries)


if __name__ == "__main__":
    main()
