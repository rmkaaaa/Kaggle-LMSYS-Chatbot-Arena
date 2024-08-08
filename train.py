from pathlib import Path
import json
import numpy as np
import pandas as pd
from sklearn.model_selection import GroupShuffleSplit
from sklearn.metrics import log_loss, confusion_matrix
from sklearn.linear_model import LogisticRegression
from sklearn.preprocessing import StandardScaler
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.ensemble import HistGradientBoostingClassifier
from scipy.sparse import hstack
import re

out = Path('output')
out.mkdir(exist_ok=True)
# %% Read the three tables | Загрузка таблиц
train, test, sample = [pd.read_csv(f'data/{n}.csv') for n in ('train','test','sample_submission')]
print(train.shape, test.shape, sample.shape)
# %% Audit identifiers | Проверка идентификаторов
assert train.id.is_unique and test.id.is_unique
assert test.id.equals(sample.id)
print('Shared IDs', train.id.isin(test.id).sum())
# %% Count missing values | Подсчёт пропусков
for frame in (train,test):
    print(frame.isna().sum().loc[lambda s:s>0].to_dict())
# %% Check one-hot votes | Проверка голосов
labels = list(sample.columns[1:])
votes = train[labels]
assert votes.isin([0,1]).all().all() and votes.sum(axis=1).eq(1).all()
y = votes.to_numpy().argmax(axis=1)
print(labels)
# %% Exclude model identities | Исключение имён моделей
fields = ['prompt','response_a','response_b']
texts = pd.concat([train[fields],test[fields]],ignore_index=True)
future = np.arange(len(train),len(texts))
print(texts.shape)
# %% Parse conversation turns | Разбор сообщений
def parse(s):
    values = json.loads(s)
    return '\n'.join(v or '' for v in values)
q, a, b = [texts[c].map(parse) for c in fields]
print('Empty',[(s=='').sum() for s in [q,a,b]])
# %% Normalize prompt groups | Группировка запросов
groups = q.iloc[:len(y)].str.lower().str.split().str.join(' ')
print('Distinct prompts',groups.nunique())
# %% Hold out entire prompts | Разделение по запросам
def split(rows,seed):
    splitter = GroupShuffleSplit(n_splits=1,test_size=.2,random_state=seed)
    left,right = next(splitter.split(rows,groups=groups.iloc[rows]))
    return rows[left], rows[right]

dev,hold = split(np.arange(len(y)),71)
fit,val = split(dev,72)
print(len(fit),len(val),len(hold))
# %% Verify group separation | Проверка пересечений
assert not set(groups.iloc[fit]) & set(groups.iloc[val])
assert not set(groups.iloc[dev]) & set(groups.iloc[hold])
print('No shared normalized prompts')
# %% Estimate vote frequencies | Доли голосов
prior = np.bincount(y[fit])/len(fit)
print(prior)
# %% Compare response lengths | Распределение длины
print(pd.DataFrame({'A':a.iloc[fit].str.len(),'B':b.iloc[fit].str.len()}).describe())
# %% Inspect matching responses | Совпадающие ответы
same = a.iloc[fit].eq(b.iloc[fit]).to_numpy()
print(same.sum(),np.bincount(y[fit][same],minlength=3))
# %% Score uniform predictions | Равные вероятности
scores, preds = {}, {}
def record(name,p):
    assert np.allclose(p.sum(axis=1),1) and np.isfinite(p).all()
    scores[name] = float(log_loss(y[val],p))
    preds[name] = p
    print(name,round(scores[name],6))

record('uniform',np.full((len(val),3),1/3))
# %% Predict the observed prior | Частотный прогноз
record('prior',np.tile(prior,(len(val),1)))
# %% Build paired features | Парные признаки
features = {}
def feature(name,func):
    left,right = [np.log1p(s.map(func).to_numpy(dtype=float)) for s in (a,b)]
    features[name] = np.column_stack([left-right,abs(left-right),left+right])
    print(name,features[name][fit].mean(axis=0).round(4))
# %% Fit standardized probes | Оценка отдельных признаков
def dense(names,rows,target,c=.1,tree=False):
    x = np.hstack([features[n] for n in names])
    scaler = StandardScaler().fit(x[rows])
    model = (HistGradientBoostingClassifier(max_iter=75,max_leaf_nodes=12,random_state=71)
             if tree else LogisticRegression(C=c,max_iter=350))
    model.fit(scaler.transform(x[rows]),y[rows])
    return model.predict_proba(scaler.transform(x[target]))
# %% Measure length | Признак — длина
feature('length', len)
# %% Test length alone | Отдельная проверка — длина
record('only_length',dense(['length'],fit,val))
# %% Measure words | Признак — слова
feature('words', lambda s:len(s.split()))
# %% Test words alone | Отдельная проверка — слова
record('only_words',dense(['words'],fit,val))
# %% Measure unique | Признак — словарь
feature('unique', lambda s:len(set(s.lower().split())))
# %% Test unique alone | Отдельная проверка — словарь
record('only_unique',dense(['unique'],fit,val))
# %% Measure lines | Признак — строки
feature('lines', lambda s:s.count('\n'))
# %% Test lines alone | Отдельная проверка — строки
record('only_lines',dense(['lines'],fit,val))
# %% Measure paragraphs | Признак — абзацы
feature('paragraphs', lambda s:s.count('\n\n'))
# %% Test paragraphs alone | Отдельная проверка — абзацы
record('only_paragraphs',dense(['paragraphs'],fit,val))
# %% Measure questions | Признак — вопросы
feature('questions', lambda s:s.count('?'))
# %% Test questions alone | Отдельная проверка — вопросы
record('only_questions',dense(['questions'],fit,val))
# %% Measure exclamations | Признак — восклицания
feature('exclamations', lambda s:s.count('!'))
# %% Test exclamations alone | Отдельная проверка — восклицания
record('only_exclamations',dense(['exclamations'],fit,val))
# %% Measure sentences | Признак — точки
feature('sentences', lambda s:s.count('.'))
# %% Test sentences alone | Отдельная проверка — точки
record('only_sentences',dense(['sentences'],fit,val))
# %% Measure commas | Признак — запятые
feature('commas', lambda s:s.count(','))
# %% Test commas alone | Отдельная проверка — запятые
record('only_commas',dense(['commas'],fit,val))
# %% Measure colons | Признак — двоеточия
feature('colons', lambda s:s.count(':'))
# %% Test colons alone | Отдельная проверка — двоеточия
record('only_colons',dense(['colons'],fit,val))
# %% Measure links | Признак — ссылки
feature('links', lambda s:s.count('http'))
# %% Test links alone | Отдельная проверка — ссылки
record('only_links',dense(['links'],fit,val))
# %% Measure code | Признак — блоки кода
feature('code', lambda s:s.count('```'))
# %% Test code alone | Отдельная проверка — блоки кода
record('only_code',dense(['code'],fit,val))
# %% Measure inline | Признак — обратные кавычки
feature('inline', lambda s:s.count('`'))
# %% Test inline alone | Отдельная проверка — обратные кавычки
record('only_inline',dense(['inline'],fit,val))
# %% Measure bold | Признак — выделение
feature('bold', lambda s:s.count('**'))
# %% Test bold alone | Отдельная проверка — выделение
record('only_bold',dense(['bold'],fit,val))
# %% Measure headers | Признак — заголовки
feature('headers', lambda s:s.count('#'))
# %% Test headers alone | Отдельная проверка — заголовки
record('only_headers',dense(['headers'],fit,val))
# %% Measure bullets | Признак — списки
feature('bullets', lambda s:s.count('\n- '))
# %% Test bullets alone | Отдельная проверка — списки
record('only_bullets',dense(['bullets'],fit,val))
# %% Measure tables | Признак — таблицы
feature('tables', lambda s:s.count('|'))
# %% Test tables alone | Отдельная проверка — таблицы
record('only_tables',dense(['tables'],fit,val))
# %% Measure braces | Признак — фигурные скобки
feature('braces', lambda s:s.count('{'))
# %% Test braces alone | Отдельная проверка — фигурные скобки
record('only_braces',dense(['braces'],fit,val))
# %% Measure digits | Признак — цифры
feature('digits', lambda s:len(re.findall(r'\d+',s)))
# %% Test digits alone | Отдельная проверка — цифры
record('only_digits',dense(['digits'],fit,val))
# %% Measure capitals | Признак — прописные буквы
feature('capitals', lambda s:len(re.findall(r'[A-Z]+',s)))
# %% Test capitals alone | Отдельная проверка — прописные буквы
record('only_capitals',dense(['capitals'],fit,val))
# %% Measure unicode | Признак — символы вне ASCII
feature('unicode', lambda s:len(re.findall(r'[^\x00-\x7f]+',s)))
# %% Test unicode alone | Отдельная проверка — символы вне ASCII
record('only_unicode',dense(['unicode'],fit,val))
# %% Measure sorry | Признак — извинения
feature('sorry', lambda s:s.lower().count('sorry'))
# %% Test sorry alone | Отдельная проверка — извинения
record('only_sorry',dense(['sorry'],fit,val))
# %% Measure cannot | Признак — отказ
feature('cannot', lambda s:s.lower().count('cannot'))
# %% Test cannot alone | Отдельная проверка — отказ
record('only_cannot',dense(['cannot'],fit,val))
# %% Measure assistant | Признак — упоминание модели
feature('assistant', lambda s:s.lower().count('as an ai'))
# %% Test assistant alone | Отдельная проверка — упоминание модели
record('only_assistant',dense(['assistant'],fit,val))
# %% Measure example | Признак — примеры
feature('example', lambda s:s.lower().count('example'))
# %% Test example alone | Отдельная проверка — примеры
record('only_example',dense(['example'],fit,val))
# %% Measure because | Признак — обоснования
feature('because', lambda s:s.lower().count('because'))
# %% Test because alone | Отдельная проверка — обоснования
record('only_because',dense(['because'],fit,val))
# %% Measure steps | Признак — шаги
feature('steps', lambda s:s.lower().count('step'))
# %% Test steps alone | Отдельная проверка — шаги
record('only_steps',dense(['steps'],fit,val))
# %% Measure however | Признак — оговорки
feature('however', lambda s:s.lower().count('however'))
# %% Test however alone | Отдельная проверка — оговорки
record('only_however',dense(['however'],fit,val))
# %% Measure numbering | Признак — нумерация
feature('numbering', lambda s:len(re.findall(r'(?m)^\d+\.',s)))
# %% Test numbering alone | Отдельная проверка — нумерация
record('only_numbering',dense(['numbering'],fit,val))
# %% Measure longest | Признак — длинные слова
feature('longest', lambda s:max(map(len,s.split()),default=0))
# %% Test longest alone | Отдельная проверка — длинные слова
record('only_longest',dense(['longest'],fit,val))
# %% Measure empty | Признак — пустые ответы
feature('empty', lambda s:int(not s.strip()))
# %% Test empty alone | Отдельная проверка — пустые ответы
record('only_empty',dense(['empty'],fit,val))
# %% Combine structural signals | Объединение признаков
names = list(features)
record('structure',dense(names,fit,val))
# %% Rank individual signals | Лучшие отдельные признаки
print(sorted((scores['only_'+n],n) for n in names)[:6])
# %% Drop lexical indicators | Только структура
record('format',dense(names[:21],fit,val))
# %% Increase regularization | Усиление регуляризации
record('shrink',dense(names,fit,val,.002))
# %% Relax regularization | Ослабление регуляризации
record('weak',dense(names,fit,val,1))
# %% Learn nonlinear interactions | Нелинейные взаимодействия
record('boost',dense(names,fit,val,tree=True))
# %% Limit lexical input | Ограничение длины текста
left,right = [s.str.slice(0,1200).to_numpy() for s in (a,b)]
print(len(left),len(right))
# %% Fit vocabulary on training responses | Словарь обучающих ответов
def vocabulary(rows):
    return TfidfVectorizer(min_df=8,max_features=8000,sublinear_tf=True,dtype=np.float32).fit(
        np.concatenate([left[rows],right[rows]]))
vec = vocabulary(fit)
print(len(vec.vocabulary_))
# %% Separate shared words from differences | Общие слова и различия
def encode(vec,rows):
    u,v = vec.transform(left[rows]),vec.transform(right[rows])
    return hstack([u-v,abs(u-v),u.minimum(v)],format='csr')
xt,xv = encode(vec,fit),encode(vec,val)
print(xt.shape,xt.nnz)
# %% Train text classifier | Текстовый классификатор
def words(x1,x2,rows,c):
    return LogisticRegression(C=c,max_iter=250).fit(x1,y[rows]).predict_proba(x2)
record('word1',words(xt,xv,fit,1))
# %% Shrink text weights | Штраф для текстовых весов
record('word02',words(xt,xv,fit,.2))
# %% Increase lexical flexibility | Слабый штраф для слов
record('word3',words(xt,xv,fit,3))
# %% Choose lexical model | Выбор текстовой модели
params = {'word1':1,'word02':.2,'word3':3}
word = min(params,key=scores.get)
print(word)
# %% Give words 10% weight | Вес текста 10%
record('mix10',(90*preds['boost']+10*preds[word])/100)
# %% Give words 20% weight | Вес текста 20%
record('mix20',(80*preds['boost']+20*preds[word])/100)
# %% Give words 30% weight | Вес текста 30%
record('mix30',(70*preds['boost']+30*preds[word])/100)
# %% Give words 40% weight | Вес текста 40%
record('mix40',(60*preds['boost']+40*preds[word])/100)
# %% Give words 50% weight | Вес текста 50%
record('mix50',(50*preds['boost']+50*preds[word])/100)
# %% Select blend including endpoints | Выбор смеси с крайними вариантами
choices = {'boost':0,word:1,**{f'mix{i}':i/100 for i in range(10,51,10)}}
best = min(choices,key=scores.get)
weight = choices[best]
print(best, min(scores,key=scores.get))
# %% Inspect ties on validation | Анализ ничьих
print(confusion_matrix(y[val],preds[best].argmax(axis=1)))
# %% Refit the selected pipeline | Повторное обучение
def refit(rows,target):
    p = dense(names,rows,target,tree=True)
    if not weight:
        return p
    vocab = vocabulary(rows)
    lexical = words(encode(vocab,rows),encode(vocab,target),rows,params[word])
    return (1-weight)*p+weight*lexical
# %% Score unseen prompt groups | Проверка новых запросов
p = refit(dev,hold)
scores['holdout'] = float(log_loss(y[hold],p))
print(scores['holdout'],confusion_matrix(y[hold],p.argmax(axis=1)))
# %% Predict public examples | Прогноз открытых примеров
submission = sample.copy()
submission[labels] = refit(np.arange(len(y)),future)
print(submission.shape)
# %% Export probabilities | Сохранение вероятностей
submission.to_csv(out/'submission.csv',index=False)
(out/'trials.json').write_text(json.dumps(scores,indent=2)+'\n')
