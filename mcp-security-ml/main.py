import pandas as pd


def main():
    dataset = pd.read_csv('dataset/apachejit_total.csv')
    print(dataset.columns)


if __name__ == "__main__":
    main()
