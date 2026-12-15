# Runbook : arrêt et redéploiement de l'environnement Azure

Environnement de démonstration : groupe de ressources `rg-marso-dev-99ff`, région `francecentral`, 24 ressources (inventaire du 15/12/2026).
Le tag [`v1.2`](https://github.com/zz75da/azurobotics/releases/tag/v1.2) fige l'architecture complète : socle, MLflow, Grafana, Evidently, alertes, pipeline Azure ML et recherche de procédures. C'est le point de départ du redéploiement.
Le tag [`v1.1`](https://github.com/zz75da/azurobotics/releases/tag/v1.1) fige l'application telle qu'elle tournait (image `robotics-demo:d66f44e…`), avant la fusion d'Azure ML et de la recherche (PR #42).

Les commandes sont écrites pour Git Bash. Dans Git Bash, préfixez les commandes `az` qui contiennent des chemins `/subscriptions/...` par `MSYS_NO_PATHCONV=1`.

---

## 1. Arrêt

### 1.1 Checklist « sauvegarde vérifiée » (avant toute suppression)

- [ ] L'archive `robotics-archive/2026-12-15/` existe et `LISEZ-MOI.md` est à jour.
- [ ] `cd robotics-archive/2026-12-15 && sha256sum -c --quiet SHA256SUMS.txt` ne signale aucune erreur.
- [ ] `git bundle verify code/azurobotics-all.bundle` répond « is okay ».
- [ ] Partage MLflow : 12 613 fichiers dans `azure/mlflow-share/` et alias `champion` relevé (version 66 le 15/12). Si l'application a tourné depuis, refaire la copie (section 2.5, à l'envers : `download-batch`).
- [ ] Modèle Azure ML de référence présent : `azure/azureml/models/robot-telemetry-anomaly-v1/.../model.joblib`.
- [ ] Attributions de rôles exportées (non faites pendant la sauvegarde automatique) :
  ```bash
  az role assignment list -g rg-marso-dev-99ff --include-inherited -o json > azure/role-assignments-rg.json
  az role assignment list --assignee 2fb78ca5-36ff-4517-94a9-ac133bf619d4 --all -o json > azure/role-assignments-github-deploy.json
  ```
- [ ] Alias MLflow `champion` corrigé si voulu (section 3).
- [ ] Workflows `Deploy` et `Retrain` désactivés : `gh workflow list -R zz75da/azurobotics --all`.

### 1.2 Commandes, dans l'ordre

```bash
RG=rg-marso-dev-99ff

# 1. Espace Azure ML : suppression définitive (sinon il reste en suppression réversible et bloque son nom)
az ml workspace delete -g $RG -n mlw-robotics-dev-99ff --permanently-delete --yes

# 2. Groupe de ressources (Container Apps, ACR et images, stockages et partage MLflow, Key Vaults, Search,
#    Log Analytics, Application Insights, alertes, identités, tableau de bord, budget du groupe)
az group delete -n $RG --yes

# 3. Purge des Key Vaults (facultatif ; ils restent récupérables 7 jours sinon, et leur nom reste pris)
az keyvault list-deleted --query "[].name" -o tsv
az keyvault purge -n kv-marso-dev-99ff --location francecentral
az keyvault purge -n kv-mlw-robotics-99ff --location francecentral

# 4. Inscriptions d'applications Entra (facultatif ; elles ne coûtent rien et restent restaurables 30 jours)
az ad app delete --id 31fbd1e0-9e8a-4805-be63-c0a791921963   # Marso Robotics - robotics-dev-99ff (Easy Auth)
az ad app delete --id 2fb78ca5-36ff-4517-94a9-ac133bf619d4   # github-azurobotics-deploy (OIDC GitHub Actions)

# 5. Variables GitHub liées à Azure (facultatif ; ce ne sont pas des secrets)
for v in AZURE_APP_NAME AZURE_CLIENT_ID AZURE_EVIDENTLY_APP_NAME AZURE_GRAFANA_APP_NAME AZURE_MLFLOW_APP_NAME \
         AZURE_REGISTRY_NAME AZURE_RESOURCE_GROUP AZURE_SUBSCRIPTION_ID AZURE_TENANT_ID; do
  gh variable delete "$v" -R zz75da/azurobotics
done

# 6. Vérifications
az group exists -n $RG                 # false
az consumption budget list -o table    # le budget budget-rg-marso-dev-99ff ne doit plus apparaître
```

Le dépôt GitHub n'est **pas** archivé : c'est un projet de portfolio, il reste actif.
Le groupe `rg-z.zeghoud-2073` (vide, aucune ressource) ne fait pas partie du projet ; il n'est pas touché ici.

---

## 2. Redéploiement depuis `v1.2`

### 2.1 Prérequis

1. **Code** : `git switch --detach v1.2` (tout est inclus : application, socle, `infra/azureml*.bicep`, `infra/search*.bicep`, `infra/budget.bicep`, `ml/` et `search/`).
2. **Inscription Entra pour Easy Auth** (si supprimée) : une application web avec, pour chaque Container App exposée,
   l'URI de redirection `https://<fqdn>/.auth/login/aad/callback` (robotics, mlflow, evidently, grafana). Les FQDN ne sont connus qu'après le déploiement de l'environnement : ajouter les URI à la fin.
   Créer un secret client et le déposer dans le Key Vault sous le nom **`entra-client-secret`** (ligne `az keyvault secret set` en 2.2).
3. **OIDC pour GitHub Actions** (si supprimée) : une inscription `github-azurobotics-deploy`, son principal de service, et deux identifiants fédérés,
   émetteur `https://token.actions.githubusercontent.com`, audience `api://AzureADTokenExchange` :
   `repo:zz75da/azurobotics:ref:refs/heads/main` et `repo:zz75da/azurobotics:environment:production`.
   Lui redonner les rôles relevés dans `role-assignments-github-deploy.json` de l'archive.
4. **Variables GitHub** : `AZURE_CLIENT_ID`, `AZURE_TENANT_ID`, `AZURE_SUBSCRIPTION_ID`, `AZURE_RESOURCE_GROUP`, `AZURE_REGISTRY_NAME`,
   `AZURE_APP_NAME`, `AZURE_MLFLOW_APP_NAME`, `AZURE_GRAFANA_APP_NAME`, `AZURE_EVIDENTLY_APP_NAME`.
5. **Piège Key Vault** : un coffre supprimé reste 7 jours en suppression réversible et son nom est réservé. Avant de redéployer avec le même nom :
   `az keyvault list-deleted` puis `az keyvault recover -n <nom>` (récupère aussi les secrets) ou `az keyvault purge -n <nom>`. Sinon, changer de nom.

### 2.2 Ordre des déploiements Bicep

Suivre « Ordre de déploiement » du README pour le socle, MLflow, Grafana, Evidently, puis :

```bash
RG=rg-marso-dev-99ff
# Socle (portée abonnement). main.parameters.json désigne l'application réelle, ca-robotics-dev-99ff
# (corrigé dans v1.2 ; ca-marso-dev-99ff était la première application d'essai, restée en image d'attente).
az deployment sub create --location francecentral --template-file infra/main.bicep \
  --parameters infra/main.parameters.json --parameters tenantId=<tenant-id> \
  deployerObjectId=$(az ad signed-in-user show --query id -o tsv)

az keyvault secret set --vault-name kv-marso-dev-99ff --name entra-client-secret --value <secret>

az deployment group create -g $RG --template-file infra/mlflow.bicep --parameters ...     # recrée le partage mlflow VIDE
#  -> restaurer les données MLflow maintenant (2.5), avant le premier démarrage de l'application
az deployment group create -g $RG --template-file infra/grafana.bicep --parameters ...
az deployment group create -g $RG --template-file infra/evidently.bicep --parameters ...
az deployment group create -g $RG --template-file infra/alerts.bicep --parameters containerAppName=ca-robotics-dev-99ff
az deployment sub create ... containerImage=crmarsodev99ff.azurecr.io/robotics-demo:<sha> entraClientId=<client-id> \
  enableIngress=true mlflowStorageName=mlflowshare containerAppName=ca-robotics-dev-99ff

# Azure ML (depuis main)
az deployment group create -g $RG --template-file infra/azureml.bicep --parameters workspaceName=mlw-robotics-dev-99ff \
  storageAccountName=stmlwrobotics99ff keyVaultName=kv-mlw-robotics-99ff applicationInsightsName=appi-robotics-dev-99ff \
  registryName=crmarsodev99ff logAnalyticsName=log-marso-dev-99ff containerAppName=ca-robotics-dev-99ff githubPrincipalId=<objet SP github>
az deployment group create -g $RG --template-file infra/azureml-identity-roles.bicep --parameters ...
az deployment group create -g $RG --template-file infra/azureml-compute.bicep --parameters workspaceName=mlw-robotics-dev-99ff storageAccountName=stmlwrobotics99ff
az deployment group create -g $RG --template-file infra/budget.bicep --parameters contactEmails='["<e-mail>"]'

# Recherche (depuis main)
az deployment group create -g $RG --template-file infra/search.bicep --parameters searchName=srch-robotics-99ff
az deployment group create -g $RG --template-file infra/search-secrets.bicep --parameters searchName=srch-robotics-99ff keyVaultName=kv-marso-dev-99ff
python search/build_index.py --endpoint https://srch-robotics-99ff.search.windows.net --key-vault kv-marso-dev-99ff
az deployment group create -g $RG --template-file infra/search-app.bicep --parameters appName=ca-search-dev-99ff \
  identityName=id-search-dev-99ff containerAppsEnvironmentName=cae-marso-dev-99ff registryName=crmarsodev99ff \
  keyVaultName=kv-marso-dev-99ff searchName=srch-robotics-99ff image=crmarsodev99ff.azurecr.io/robotics-search:<tag>
```

Après chaque déploiement Azure ML, vérifier que l'identité de l'espace n'a aucun rôle sur le groupe ni sur les ressources de l'application.

### 2.3 Reconstruction des images (ACR inclus)

Le registre est recréé vide par `main.bicep`. Les 4 images se reconstruisent depuis le code :

```bash
az acr build -r crmarsodev99ff -t robotics-demo:$(git rev-parse HEAD) -t robotics-demo:latest .
az acr build -r crmarsodev99ff -t mlflow-server:latest mlflow-server
az acr build -r crmarsodev99ff -t grafana-robotics:latest --build-arg SUBSCRIPTION_ID=$(az account show --query id -o tsv) grafana
az acr build -r crmarsodev99ff -t robotics-search:$(git rev-parse --short HEAD) -f search/Dockerfile .
```

L'image `azureml/azureml_…` est reconstruite par Azure ML lui-même à la première soumission du pipeline.

### 2.4 Modèle Azure ML de référence

Réenregistrer la version de référence depuis l'archive (F1 0,879 sur AI4I) ou relancer le pipeline (`python ml/submit_pipeline.py … --compute cpu-ds2 --use-compute-identity`) :

```bash
az ml model create -g $RG -w mlw-robotics-dev-99ff -n robot-telemetry-anomaly --type custom_model \
  --path "<archive>/azure/azureml/models/robot-telemetry-anomaly-v1/robot-telemetry-anomaly/model_dir" \
  --tags dataset="AI4I 2020 (UCI 601)" f1=0.879 roc_auc=0.9814 f1_threshold=0.5
```

### 2.5 Restauration des données MLflow et Evidently

```bash
export AZURE_STORAGE_ACCOUNT=strobotics99ff
export AZURE_STORAGE_KEY="$(az storage account keys list -g $RG -n $AZURE_STORAGE_ACCOUNT --query "[0].value" -o tsv)"
az storage file upload-batch --destination mlflow --source "<archive>/azure/mlflow-share"
unset AZURE_STORAGE_KEY AZURE_STORAGE_ACCOUNT
```

`operations/schedule.json` contient `"enabled": true` (réentraînement toutes les 15 minutes, avec promotion automatique en `champion`).
Pour ne pas le relancer, mettre `"enabled": false` dans une copie avant l'envoi.

### 2.6 Réactivation des workflows

```bash
gh workflow enable deploy.yml -R zz75da/azurobotics
gh workflow enable retrain.yml -R zz75da/azurobotics
```

### 2.7 Vérifications

```bash
# Révision active saine
az containerapp revision list -g $RG -n ca-robotics-dev-99ff --query "[?properties.active].{rev:name, health:properties.healthState, state:properties.runningState}" -o table
# Redirection Entra : une requête anonyme doit renvoyer 302 vers login.microsoftonline.com
curl -sI https://<fqdn-de-l-application>/ | grep -iE "^HTTP|^location"
# Alias MLflow et nombre de versions
cat <archive>/azure/mlflow-share/mlruns/models/robot-telemetry-isolation-forest/aliases/champion
```

Puis vérifier les rôles de l'identité Azure ML, les coûts sous 48 h et l'alerte budgétaire.

---

## 3. MLflow : alias `champion`

État au 15/12/2026 (lecture seule, rien n'a été modifié) :

- Le planificateur de l'application promeut chaque nouveau modèle en `champion`. L'alias est passé de la version 60 à la **version 66**.
- La version 60 (14/12) est un `RandomForestAnomalyDetector` entraîné sur **1 200 lignes d'un fichier téléversé** (`uploaded-csv`), pas sur AI4I. La version 66 (15/12) est une `IsolationForest` sur 600 lignes. Les deux ont des scores parfaits (1.0), sans valeur de référence.
- **Aucune version du registre MLflow n'a le F1 0,879.** Ce modèle de référence est le modèle Azure ML `robot-telemetry-anomaly` v1.
  La seule version MLflow entraînée sur AI4I est la **version 10** (26/10, Random Forest, 10 000 lignes, F1 0,5231 : le modèle à 4 colonnes d'origine).
- L'application ne charge pas son modèle depuis l'alias `champion` (elle l'écrit seulement) : le corriger ne change pas les prédictions de la démonstration.

Pour remettre `champion` sur la version 10, **avant l'arrêt**. D'abord arrêter le planificateur (bouton d'arrêt de l'interface, `POST /api/jobs/stop`), sinon il repromeut un modèle dans les 15 minutes :

```bash
az containerapp exec -g rg-marso-dev-99ff -n ca-robotics-dev-99ff --command python
>>> from mlflow import MlflowClient
>>> MlflowClient("file:/mnt/mlflow/mlruns").set_registered_model_alias("robot-telemetry-isolation-forest", "champion", "10")
```

**Au redéploiement**, sur une copie de l'archive avant l'envoi (2.5) :

```bash
python -c "from mlflow import MlflowClient; MlflowClient('file:///C:/chemin/copie/mlflow-share/mlruns').set_registered_model_alias('robot-telemetry-isolation-forest', 'champion', '10')"
```

Pour avoir le modèle F1 0,879 dans MLflow, il faudrait l'y enregistrer à partir du `model.joblib` Azure ML archivé (non fait).

---

## 4. Ressources hors Bicep

Inventaire comparé aux fichiers `infra/*.bicep` de `main` le 15/12/2026. Rien de ceci n'est recréé par un redéploiement Bicep.

| Élément | Ce qu'on perd en supprimant sans sauvegarde | Comment le recréer |
| --- | --- | --- |
| Données du partage Azure Files `mlflow` (runs, registre 66 versions, Evidently, `schedule.json`, `staging/`) | Tout l'historique MLflow et Evidently | Archive `azure/mlflow-share/`, section 2.5 |
| Modèle Azure ML `robot-telemetry-anomaly` v1, jobs, environnements, composants | Le modèle de référence F1 0,879 et l'historique des 5 jobs | Section 2.4 ; métadonnées dans `azure/azureml/` |
| Index Azure AI Search `maintenance-procedures` (40 documents) | Rien d'unique : il vient de `docs/maintenance/` | `python search/build_index.py` |
| Images de l'ACR (5 dépôts) | Rien d'unique : elles viennent du code | Section 2.3 |
| Secrets du Key Vault `entra-client-secret`, `github-retrain-token` | Les valeurs | Nouveau secret client Entra ; nouveau jeton GitHub (pour le réentraînement sur dérive) |
| Secrets `search-admin-key`, `search-query-key` | Rien | `infra/search-secrets.bicep` |
| 2 inscriptions d'applications Entra, leurs principaux de service, 4 identifiants fédérés OIDC | Connexion Entra et OIDC | Prérequis 2.1 ; manifestes dans `azure/entra/` |
| Attributions de rôles du principal GitHub | Les droits de `deploy.yml` | Export de la checklist 1.1 |
| Variables GitHub du dépôt | Configuration des workflows | Prérequis 2.1 |
| Container App `ca-marso-dev-99ff` (première application d'essai, révision 0000001, image `latest`) | Rien d'utile | Correspond à `main.parameters.json` ; l'application réelle est `ca-robotics-dev-99ff` |
| Tableau de bord du portail (`…-dashboard`) | La disposition du tableau de bord | À refaire dans le portail ; définition dans `azure/export-rg-marso-dev-99ff.json` |
| Groupe d'actions « Application Insights Smart Detection » | Rien | Créé automatiquement par Application Insights |
| Authentication-as-ARM sur l'ACR | Rien | Déclaré dans `infra/modules/container-registry.bicep` |
