# scripts/evaluate.py

import pandas as pd
from sklearn.model_selection import StratifiedKFold, cross_validate
import joblib
import json
import yaml
import os

# оценка качества модели
def evaluate_model():
    # прочитайте файл с гиперпараметрами params.yaml
    with open('params.yaml', 'r') as fd:
        params = yaml.safe_load(fd)
    # загрузите результат прошлого шага: fitted_model.pkl
    with open('models/fitted_model.pkl', 'rb') as file:
        model = joblib.load(file)
        # реализуйте основную логику шага с использованием прочтённых гиперпараметров
    data = pd.read_csv('data/initial_data.csv')
    X = data.drop(columns=params['target_col'])
    y = data[params['target_col']]
    cv_strategy = StratifiedKFold(n_splits=params['n_splits'])
    cv_res = cross_validate(
        model,
        X,
        y,
        cv=cv_strategy,
        n_jobs=params['n_jobs'],
        scoring=params['metrics']
        )

    for key, value in cv_res.items():
        cv_res[key] = round(value.mean(), 3)
    # сохраните результата кросс-валидации в cv_res.json
    os.makedirs('cv_results', exist_ok=True)
    with open('cv_results/cv_res.json', 'w', encoding='utf-8') as f:
    # Сохраняем словарь в файл в формате JSON
        json.dump(cv_res, f, ensure_ascii=False, indent=4)


if __name__ == '__main__':
    evaluate_model()