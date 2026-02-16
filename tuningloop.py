from sklearn.datasets import load_iris
from sklearn.model_selection import train_test_split
import numpy as np
import anthropic
from sklearn.datasets import make_classification
from sklearn.ensemble import RandomForestClassifier
import json

#-----------------------Setup Anthropic Client-----------------------#
client = anthropic.Anthropic()

# Helper prompt (persistent system instruction)
helper_prompt = """You are a hyperparameter tuning assistant. Given the history of
parameter configurations and their scores, suggest the next set of parameters to try.
Return ONLY a valid JSON dictionary , with no trailing or following characters like markdown formatting or explanations."""

def get_claude_response(user_prompt, helper_prompt=helper_prompt):
    message = client.messages.create(
        model="claude-opus-4-6",
        max_tokens=1024,
        system=helper_prompt,
        messages=[
            {"role": "user", "content": user_prompt}
        ]
    )
    return message.content[0].text



#------------- A more challenging synthetic dataset for ensemble methods--------------------#

print("Creating Dataset...")

X_hard, y_hard = make_classification(
    n_samples=2000,
    n_features=20,
    n_informative=10,       # only 10 features are useful
    n_redundant=5,          # 5 are linear combinations
    n_clusters_per_class=3, # multiple clusters per class (non-convex)
    flip_y=0.1,             # 10% label noise
    class_sep=0.5,          # low class separation
    random_state=42
)

X_train_h, X_test_h, y_train_h, y_test_h = train_test_split(
    X_hard, y_hard, test_size=0.2, random_state=42
)

print(f"Dataset shape: {X_hard.shape}")
print(f"Train: {X_train_h.shape}, Test: {X_test_h.shape}")

#------------------------------Starting the iterative tuning loop----------------------------------#


n_iterations = 5
history = []

for i in range(n_iterations):
    # Build user prompt with full history
    user_prompt = f"""Model: RandomForestClassifier
Parameter space: n_estimators (50-300), max_depth (3-20), min_samples_split (2-10)

History of attempts:
{history if history else 'No attempts yet'}

Suggest the next parameter configuration to try."""

    response = get_claude_response(user_prompt)
    suggested_params = json.loads(response)
    
    # Train and evaluate with suggested params
    model = RandomForestClassifier(**suggested_params, random_state=42)
    model.fit(X_train_h, y_train_h)
    score = model.score(X_test_h, y_test_h)
    
    # Update history
    history.append({"params": suggested_params, "score": round(score, 4)})
    print(f"[{i+1}/{n_iterations}] {suggested_params} → {score:.4f}")

#-------------------------------END----------------------------------#

