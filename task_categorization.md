# Context
We have a dataset of images grouped by visual similarity.

# Cluster Info
Cluster ID: {{cluster_id}}
Representative Keywords: {{keywords}}

# Task
Label the following images. The expected labels are: {{allowed_labels}}.

# Input Data
{{data_json}}

# Output Format
Provide a JSON list of objects:
[
  {"id": "image_1", "label": "cat", "confidence": 0.95, "reasoning": "Visible whiskers and pointed ears."},
  ...
]
