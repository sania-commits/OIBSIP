import argparse
from pathlib import Path
import joblib

def predict(message):
    model = joblib.load(Path(__file__).resolve().parent / 'models/spam_classifier.joblib')
    return 'spam' if model.predict([message])[0] == 1 else 'ham'

if __name__ == '__main__':
    parser = argparse.ArgumentParser()
    parser.add_argument('message')
    print(predict(parser.parse_args().message))
