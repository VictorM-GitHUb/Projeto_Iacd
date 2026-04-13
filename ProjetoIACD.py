import matplotlib.pyplot as plt
import pandas as pd
from sklearn import preprocessing, tree
from sklearn.impute import SimpleImputer
from sklearn.metrics import classification_report, confusion_matrix, roc_auc_score
from sklearn.neighbors import KNeighborsClassifier
from sklearn.model_selection import train_test_split, cross_val_score
from sklearn.pipeline import Pipeline
from sklearn.compose import ColumnTransformer
from sklearn.preprocessing import OneHotEncoder, StandardScaler
import numpy as np

# Carregar o dataset
df = pd.read_csv('hcc_dataset.csv')

# Drop de colunas desnecessárias
df = df.drop(columns=["Encephalopathy", "Ascites"])
   
# Separar as features e o alvo
X = df.drop(columns=["Class"])  # Remover a coluna "Class" dos dados de entrada
y = df['Class']  # Definir a coluna "Class" como o alvo

# Identificar colunas categóricas e numéricas
categorical_cols = X.select_dtypes(include=['object']).columns.tolist()
numeric_cols = X.select_dtypes(include=['number']).columns.tolist()

# Pipeline para preprocessamento de dados
numeric_transformer = Pipeline(steps=[
    ('imputer', SimpleImputer(strategy='mean')),
    ('scaler', StandardScaler())
])

categorical_transformer = Pipeline(steps=[
    ('imputer', SimpleImputer(strategy='most_frequent')),
    ('onehot', OneHotEncoder(handle_unknown='ignore'))
])

preprocessor = ColumnTransformer(
    transformers=[
        ('num', numeric_transformer, numeric_cols),
        ('cat', categorical_transformer, categorical_cols)
    ])

# Dividir os dados em conjuntos de treinamento e teste
X_train, X_test, y_train, y_test = train_test_split(X, y, test_size=0.3, random_state=42)


# Pipeline para Decision Tree
dt_pipeline = Pipeline(steps=[('preprocessor', preprocessor),
                              ('classifier', tree.DecisionTreeClassifier(class_weight='balanced', random_state=42))])

# Pipeline para KNN
knn_pipeline = Pipeline(steps=[('preprocessor', preprocessor),
                               ('classifier', KNeighborsClassifier())])

# Validação cruzada com k-fold
cv_scores_dt = cross_val_score(dt_pipeline, X_train, y_train, cv=5, scoring='accuracy')
cv_scores_knn = cross_val_score(knn_pipeline, X_train, y_train, cv=5, scoring='accuracy')

print("Cross-Validation Scores (Decision Tree):", cv_scores_dt)
print("Cross-Validation Scores (KNN):", cv_scores_knn)
print("Mean CV Score (Decision Tree):", np.mean(cv_scores_dt))
print("Mean CV Score (KNN):", np.mean(cv_scores_knn))

def plot_cross_val_results(cv_scores_dt, cv_scores_knn):
    plt.figure(figsize=(10, 6))

    # Médias dos scores para Decision Tree e KNN
    mean_scores_dt = np.mean(cv_scores_dt)
    mean_scores_knn = np.mean(cv_scores_knn)

    # Plotar os scores
    plt.bar(['Decision Tree', 'KNN'], [mean_scores_dt, mean_scores_knn], color=['blue', 'green'])

    # Adicionar rótulos e título
    plt.xlabel('Classifier')
    plt.ylabel('Mean CV Score')
    plt.title('Cross-Validation Mean Scores')
    plt.ylim(0, 1)

    # Mostrar valores acima das barras
    for i, score in enumerate([mean_scores_dt, mean_scores_knn]):
        plt.text(i, score + 0.02, f'{score:.2f}', ha='center')

    # Exibir o gráfico
    plt.show()

# Chamar a função para plotar os resultados do cross-validation
plot_cross_val_results(cv_scores_dt, cv_scores_knn)

# # Chamar a função para plotar os resultados do cross-validation
plt.figure(figsize=(10, 6))
plt.plot(range(1, 6), cv_scores_knn, marker='o', linestyle='--', color='b', label='KNN Classifier')
plt.title('Cross-Validation Scores for KNN Classifier')
plt.xlabel('Fold Number')
plt.ylabel('Accuracy Score')
plt.ylim(0, 1)
plt.xticks(range(1, 6))
plt.legend()
plt.grid(True)
plt.show()


# Treinar e avaliar o modelo de Árvore de Decisão
dt_pipeline.fit(X_train, y_train)
y_pred_dt = dt_pipeline.predict(X_test)

# Treinar e avaliar o modelo KNN
knn_pipeline.fit(X_train, y_train)
y_pred_knn = knn_pipeline.predict(X_test)


# Resultados para Decision Tree
print("Decision Tree Classifier:")
print(classification_report(y_test, y_pred_dt))
cm_dt = confusion_matrix(y_test, y_pred_dt)

# Resultados para KNN
print("KNN Classifier:")
print(classification_report(y_test, y_pred_knn))
cm_knn = confusion_matrix(y_test, y_pred_knn)

# Função para plotar matriz de confusão com rótulos detalhados
def plot_confusion_matrix(cm, title):
    fig, ax = plt.subplots()
    cax = ax.matshow(cm, cmap=plt.cm.Blues)
    plt.title(title)
    plt.colorbar(cax)
    ax.set_xticks([0, 1])
    ax.set_xticklabels(['Dies', 'Lives'])
    ax.set_yticks([0, 1])
    ax.set_yticklabels(['Dies', 'Lives'])
    plt.xlabel('Predicted')
    plt.ylabel('True')
    for (i, j), val in np.ndenumerate(cm):
        label = ('TP' if i == j and i == 1 else
                 'FP' if i != j and j == 1 else
                 'FN' if i != j and j == 0 else
                 'TN')
        plt.text(j, i, f'{val}\n({label})', ha='center', va='center')
    plt.show()

# Plotar matrizes de confusão
plot_confusion_matrix(cm_dt, "Confusion Matrix - Decision Tree")
plot_confusion_matrix(cm_knn, "Confusion Matrix - KNN")

# Calcular ROC AUC
roc_auc_dt = roc_auc_score(y_test, dt_pipeline.predict_proba(X_test)[:, 1])
roc_auc_knn = roc_auc_score(y_test, knn_pipeline.predict_proba(X_test)[:, 1])
print(f'Decision Tree ROC AUC: {roc_auc_dt}')
print(f'KNN ROC AUC: {roc_auc_knn}')
