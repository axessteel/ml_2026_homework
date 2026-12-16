"""NASA C-MAPSS FD001. Одна оценка на конец доступной истории двигателя."""
from pathlib import Path
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
from sklearn.ensemble import RandomForestRegressor

ROOT = Path(__file__).resolve().parent
SENSORS = [f's{i}' for i in range(1, 22)]
COLUMNS = ['engine','cycle','op1','op2','op3'] + SENSORS

def check(d, *, partial=False):
    missing = set(COLUMNS) - set(d)
    if missing:
        raise ValueError('Нет столбца ' + sorted(missing)[0])
    if d.empty or not np.isfinite(d[COLUMNS]).all().all():
        raise ValueError('Нужны конечные числовые значения')
    first = d.groupby('engine').cycle.transform('first') if partial else 1
    if not d.cycle.eq(d.groupby('engine').cumcount()+first).all():
        raise ValueError('Нарушен порядок циклов')
    if d.groupby('engine').size().min() < 20:
        raise ValueError('Нужно хотя бы 20 циклов')

def read(part):
    d = pd.read_csv(ROOT/f'data/{part}_FD001.txt',sep=r'\s+',header=None)
    d.columns = COLUMNS
    print(part,d.shape,'пропуски',d.isna().sum().sum(),'дубли',d.duplicated().sum())
    check(d)
    return d

def features(d, cols, *, partial=False):
    check(d, partial=partial)
    groups = d.groupby('engine')[cols]
    avg = groups.rolling(20).mean().droplevel(0).sort_index()
    recent = groups.rolling(5).mean().droplevel(0).sort_index()
    return pd.concat([d[['cycle']],avg.add_prefix('mean_'),
                      (recent-avg).add_prefix('delta_')],axis=1)

def save(name,x,y):
    plt.xlabel(x)
    plt.ylabel(y)
    plt.grid(alpha=.2)
    plt.tight_layout()
    plt.savefig(ROOT/(name+'.png'),dpi=160)
    plt.close()

def main():
    import argparse
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('-e', '--engine', type=int)
    group = parser.add_mutually_exclusive_group()
    group.add_argument('--cycles', type=int)
    group.add_argument('--last-rows', type=int)
    args = parser.parse_args()
    if args.engine is None and (args.cycles is not None or args.last_rows is not None):
        parser.error('Укажите двигатель через -e')
    train = read('train')
    test = read('test')
    life = train.groupby('engine').cycle.max()
    cols = [c for c in SENSORS if train[c].nunique()>1]
    print(cols,life.describe())
    target = train.engine.map(life)-train.cycle
    x = features(train,cols).dropna()
    forest = RandomForestRegressor(n_estimators=100,min_samples_leaf=8,
                                   random_state=42,n_jobs=-1)
    forest.fit(x,target.loc[x.index])
    if args.engine is not None:
        history = test[test.engine == args.engine]
        if history.empty:
            parser.error('Нет такого двигателя')
        n = args.cycles if args.cycles is not None else len(history)
        if not 1 <= n <= len(history):
            parser.error('Недоступный цикл')
        if args.last_rows is not None:
            if not 1 <= args.last_rows <= n:
                parser.error('Недоступное число строк')
            if args.last_rows < 20:
                parser.error('Нужно хотя бы 20 циклов')
        if n < 20:
            parser.error('Нужно хотя бы 20 циклов')
        window = history.head(n).tail(args.last_rows or n)
        row = features(window, cols, partial=True).tail(1)
        estimate = forest.predict(row)[0]
        print(f'RUL: {estimate:.2f} цикла'.replace('.', ','))
        return
    last = test.groupby('engine').tail(1).sort_values('engine')
    pred = forest.predict(features(test,cols).loc[last.index])
    baseline = np.maximum(0,life.median()-last.cycle.to_numpy())
    truth = np.loadtxt(ROOT/'data/RUL_FD001.txt')
    assert np.array_equal(last.engine,np.arange(1,101)) and truth.shape==(100,)
    out = last[['engine','cycle','s2','s11']].copy()
    out['actual'], out['baseline'], out['forest'] = truth,baseline,pred
    out['error'] = pred-truth
    out.to_csv(ROOT/'predictions.csv',index=False,float_format='%.6f')
    for name in ['baseline','forest']:
        err = out[name]-truth
        print(name,'MAE, RMSE',err.abs().mean(),np.sqrt((err**2).mean()))
    bands = pd.cut(out.actual,[0,30,60,90,120,200])
    summary = out.error.abs().groupby(bands,observed=True).agg(['size','mean'])
    print(summary)
    summary.to_csv(ROOT/'bands.csv')
    plt.bar(['1–30','31–60','61–90','91–120','121–200'],summary['mean'],color='#175685')
    save('bands','Фактический остаток, циклы','MAE случайного леса, циклы')
    print(len(x),out.iloc[6].to_dict())
    print(out.loc[[out.error.idxmin(),out.error.idxmax()]].round(2))
    try:
        features(test[test.engine==7].head(10),cols)
    except ValueError as e:
        print(e)
    else:
        raise AssertionError('Короткая история принята')
    plt.rcParams.update({'font.size':12,'axes.spines.top':False,'axes.spines.right':False})
    edges = np.arange(120,401,40)
    print(np.histogram(life,edges))
    plt.hist(life,bins=edges,color='#175685',edgecolor='white')
    plt.xticks(edges)
    save('life','Ресурс до отказа, циклы','Число учебных двигателей')
    signal = train[train.engine==1].set_index('cycle').s11
    plt.plot(signal,color='#a4bac9',label='Измерение')
    plt.plot(signal.rolling(20).mean(),color='#d3541a',label='Среднее за 20 циклов')
    plt.legend()
    print(signal.head(20).mean(),signal.tail(20).mean())
    save('signal','Цикл двигателя № 1 в обучении','Канал s11, шкала набора')
    plt.plot([0,160],[0,160],'--',color='#666',label='Точное совпадение')
    plt.scatter(truth,baseline,color='#98a5ae',label='По наработке',alpha=.65)
    plt.scatter(truth,pred,color='#00649b',label='Случайный лес',alpha=.8)
    plt.legend()
    save('quality','Фактический остаток, циклы','Оценка остатка, циклы')

if __name__=='__main__':
    main()
