import random
import numpy as np
from sklearn.model_selection import StratifiedKFold, cross_val_score
from models.model_utils import FEATURES, make_models

def genetic_feature_selection(df, population_size=8, generations=5, sample_size=4000):
    """
    Small educational genetic algorithm for feature selection.
    Fitness is mean 3-fold CV ROC-AUC using Logistic Regression.
    It runs on a stratified sample to reduce runtime on ordinary laptops.
    """
    random.seed(42)
    np.random.seed(42)
    if len(df) > sample_size:
        # Preserve the original target proportions while keeping the total sample
        # close to sample_size (rather than taking sample_size from each class).
        pieces = []
        for label, group in df.groupby("diabetes"):
            count = max(1, round(sample_size * len(group) / len(df)))
            pieces.append(group.sample(n=min(count, len(group)), random_state=42))
        sample = (
            __import__("pandas").concat(pieces)
            .sample(frac=1, random_state=42)
            .reset_index(drop=True)
        )
    else:
        sample = df.copy()
    X, y = sample[FEATURES], sample["diabetes"]
    n = len(FEATURES)
    cv = StratifiedKFold(n_splits=3, shuffle=True, random_state=42)

    def repair(chrom):
        if sum(chrom) == 0:
            chrom[random.randrange(n)] = 1
        return chrom

    def fitness(chrom):
        selected = [FEATURES[i] for i,v in enumerate(chrom) if v]
        model = make_models(selected)["Logistic Regression"]
        return float(cross_val_score(model, X[selected], y, cv=cv, scoring="roc_auc", n_jobs=-1).mean())

    population = [repair([random.randint(0,1) for _ in range(n)]) for _ in range(population_size)]
    history=[]
    for gen in range(generations):
        scored=sorted([(fitness(c), c) for c in population], key=lambda z:z[0], reverse=True)
        history.append({"Generation":gen+1, "Best CV ROC-AUC":scored[0][0],
                        "Selected features":", ".join(FEATURES[i] for i,v in enumerate(scored[0][1]) if v)})
        next_pop=[scored[0][1][:], scored[1][1][:]]
        while len(next_pop)<population_size:
            p1=random.choice(scored[:max(2,population_size//2)])[1]
            p2=random.choice(scored[:max(2,population_size//2)])[1]
            cut=random.randint(1,n-1)
            child=p1[:cut]+p2[cut:]
            child=[(1-v if random.random()<0.08 else v) for v in child]
            next_pop.append(repair(child))
        population=next_pop
    best=sorted([(fitness(c),c) for c in population], key=lambda z:z[0], reverse=True)[0]
    selected=[FEATURES[i] for i,v in enumerate(best[1]) if v]
    return selected, best[0], history, len(sample)
