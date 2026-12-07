"""Class definitions shared by training, evaluation and inference."""

# Severity grades, in order (index = grade).
CLASS_NAMES = ["No_DR", "Mild", "Moderate", "Severe", "Proliferate_DR"]

CLASS_LABELS_FR = {
    "No_DR": "Pas de rétinopathie",
    "Mild": "Rétinopathie légère",
    "Moderate": "Rétinopathie modérée",
    "Severe": "Rétinopathie sévère",
    "Proliferate_DR": "Rétinopathie proliférante",
}

# Folder names accepted for each grade (case-insensitive), so different Kaggle exports work as-is.
CLASS_ALIASES = {
    "No_DR": {"no_dr", "nodr", "no dr", "healthy", "normal", "0"},
    "Mild": {"mild", "mild_dr", "mild dr", "1"},
    "Moderate": {"moderate", "moderate_dr", "moderate dr", "2"},
    "Severe": {"severe", "severe_dr", "severe dr", "3"},
    "Proliferate_DR": {"proliferate_dr", "proliferative_dr", "proliferate", "proliferative", "proliferate dr", "4"},
}

IMG_SIZE = 224
DISCLAIMER = ("Démonstration à but pédagogique : ce modèle n'est pas un dispositif médical "
              "et ne remplace pas l'avis d'un ophtalmologue.")
