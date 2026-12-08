import csv
import json
import os
import re
from collections import defaultdict
from pathlib import Path

import joblib
from datasets import load_dataset
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import accuracy_score, f1_score
from sklearn.model_selection import train_test_split
from sklearn.pipeline import FeatureUnion, Pipeline

MODEL_DIR = Path("models")
MODEL_PATH = MODEL_DIR / "intent_classifier.joblib"
RESPONSES_PATH = MODEL_DIR / "reference_responses.json"
MESSY_CSV_PATH = Path("data/messy_queries.csv")

CONFIDENCE_THRESHOLD = float(os.getenv("CONFIDENCE_THRESHOLD", "0.35"))
FALLBACK_REPLY = (
    "I'm not sure I understood your request. Could you rephrase it or contact "
    "customer support at 1-800-555-0199?"
)

PLACEHOLDER_VALUES = {
    "Order Number": "ORD-12345",
    "order number": "ORD-12345",
    "Invoice Number": "INV-98765",
    "Tracking Number": "TRK-555123",
    "tracking number": "TRK-555123",
    "Person Name": "Alex Taylor",
    "Client Name": "Alex Taylor",
    "Client First Name": "Alex",
    "Client Last Name": "Taylor",
    "Client Full Name": "Alex Taylor",
    "Salutation": "Hello",
    "Company Name": "Acme Store",
    "Company": "Acme Store",
    "Website URL": "https://support.example.com",
    "Login Page URL": "https://support.example.com/login",
    "Account Recovery Page URL": "https://support.example.com/recover",
    "Password Recovery Page URL": "https://support.example.com/reset-password",
    "Online Company Portal Info": "Customer Portal",
    "Customer Support Phone Number": "1-800-555-0199",
    "Toll-Free Number": "1-800-555-0199",
    "Customer Support Email": "support@example.com",
    "Customer Support Hours": "Mon-Fri 9:00 AM - 6:00 PM EST",
    "Account Type": "Standard",
    "Account Category": "Personal",
    "Profile Type": "Standard",
    "Online Order Interaction": "Manage Orders",
    "Order Status": "Order Status",
    "Order Tracking": "Track Order",
    "Date Range": "3-5 business days",
    "Refund Amount": "$49.99",
    "Money Amount": "$49.99",
    "Currency Symbol": "$",
    "Delivery City": "Austin",
    "Delivery Country": "United States",
    "Store Location": "Downtown Flagship Store",
    "Settings": "Account Settings",
    "Profile": "User Profile",
    "Account Change": "Edit Account",
    "Upgrade Account": "Upgrade Plan",
    "Forgot Password": "Forgot Password",
    "Forgot PIN": "Forgot PIN",
    "PIN Code": "1234",
    "Cancel Purchase": "Cancel Order",
    "Live Chat Support": "Live Chat",
}


def replace_placeholders(text: str) -> str:
    """Replace {{placeholder}} tokens using PLACEHOLDER_VALUES, falling back to label text."""
    # Fix rare malformed quadruple-brace tokens like {{{{Account Type}} in Bitext
    cleaned = text.replace("{{{{", "{{")
    return re.sub(
        r"\{\{([^}]+)\}\}",
        lambda m: PLACEHOLDER_VALUES.get(m.group(1).strip(), m.group(1).strip()),
        cleaned,
    )


def build_pipeline() -> Pipeline:
    """Build TF-IDF (word + char n-grams) + LogisticRegression intent classifier."""
    features = FeatureUnion(
        transformer_list=[
            (
                "word_tfidf",
                TfidfVectorizer(
                    analyzer="word",
                    ngram_range=(1, 2),
                    sublinear_tf=True,
                ),
            ),
            (
                "char_tfidf",
                TfidfVectorizer(
                    analyzer="char_wb",
                    ngram_range=(3, 5),
                    sublinear_tf=True,
                ),
            ),
        ]
    )
    return Pipeline(
        steps=[
            ("features", features),
            ("clf", LogisticRegression(C=5.0, max_iter=1000, random_state=42)),
        ]
    )


def predict_with_threshold(
    pipeline: Pipeline, texts: list[str], threshold: float = CONFIDENCE_THRESHOLD
) -> list[tuple[str, float, bool]]:
    """Return (intent_or_fallback, confidence, is_fallback) for each input text."""
    probs = pipeline.predict_proba(texts)
    classes = pipeline.classes_
    results = []
    for row in probs:
        best_idx = int(row.argmax())
        conf = float(row[best_idx])
        intent = str(classes[best_idx])
        if conf < threshold:
            results.append(("out_of_scope", conf, True))
        else:
            results.append((intent, conf, False))
    return results


def evaluate_messy_queries(pipeline: Pipeline, csv_path: Path, threshold: float) -> None:
    """Evaluate trained pipeline on hand-written messy queries (typos, slang, OOS)."""
    with csv_path.open("r", encoding="utf-8") as f:
        rows = list(csv.DictReader(f))

    texts = [r["instruction"] for r in rows]
    expected = [r["intent"] for r in rows]
    preds = predict_with_threshold(pipeline, texts, threshold=threshold)

    in_scope_idx = [i for i, y in enumerate(expected) if y != "out_of_scope"]
    oos_idx = [i for i, y in enumerate(expected) if y == "out_of_scope"]

    overall_acc = accuracy_score(expected, [p[0] for p in preds])
    in_scope_acc = accuracy_score(
        [expected[i] for i in in_scope_idx],
        [preds[i][0] for i in in_scope_idx],
    )
    oos_rejected = sum(1 for i in oos_idx if preds[i][2])

    print(f"\n--- Messy Queries Evaluation ({len(rows)} queries, threshold={threshold:.2f}) ---")
    print(f"Overall accuracy (with OOS rejection): {overall_acc:.4f} ({sum(e == p[0] for e, p in zip(expected, preds))}/{len(rows)})")
    print(f"In-scope accuracy: {in_scope_acc:.4f} ({sum(expected[i] == preds[i][0] for i in in_scope_idx)}/{len(in_scope_idx)})")
    print(f"Out-of-scope fallback rate: {oos_rejected}/{len(oos_idx)} ({oos_rejected / len(oos_idx):.4f})")
    print("\nPer-query breakdown:")
    for text, exp, (pred, conf, is_fb) in zip(texts, expected, preds):
        status = "OK" if pred == exp else "MISS"
        fb_tag = " [FALLBACK]" if is_fb else ""
        print(f"  [{status}] {text!r:42} -> pred={pred:24} exp={exp:24} conf={conf:.3f}{fb_tag}")


def main() -> None:
    ds = load_dataset("bitext/Bitext-customer-support-llm-chatbot-training-dataset")
    train_data = ds["train"]

    print("Column names:", train_data.column_names)
    print("Total rows:", len(train_data))
    print("Sample rows:")
    for i in range(3):
        row = train_data[i]
        print(f"  Row {i}: intent={row['intent']!r}, category={row['category']!r}, flags={row['flags']!r}, instruction={row['instruction']!r}")

    instructions = list(train_data["instruction"])
    intents = list(train_data["intent"])
    cleaned_responses = [replace_placeholders(r) for r in train_data["response"]]

    # Stratified 80 / 10 / 10 split
    X_train, X_temp, y_train, y_temp, r_train, _ = train_test_split(
        instructions,
        intents,
        cleaned_responses,
        test_size=0.20,
        random_state=42,
        stratify=intents,
    )
    X_val, X_test, y_val, y_test = train_test_split(
        X_temp,
        y_temp,
        test_size=0.50,
        random_state=42,
        stratify=y_temp,
    )
    print(f"\nSplit sizes -> train: {len(X_train)}, val: {len(X_val)}, test: {len(X_test)}")

    pipeline = build_pipeline()
    pipeline.fit(X_train, y_train)

    val_preds = pipeline.predict(X_val)
    val_acc = accuracy_score(y_val, val_preds)
    val_f1 = f1_score(y_val, val_preds, average="macro")
    print(f"\nValidation metrics -> accuracy: {val_acc:.4f}, macro-F1: {val_f1:.4f}")

    test_preds = pipeline.predict(X_test)
    test_acc = accuracy_score(y_test, test_preds)
    test_f1 = f1_score(y_test, test_preds, average="macro")
    print(f"Test metrics       -> accuracy: {test_acc:.4f}, macro-F1: {test_f1:.4f}")

    # Evaluate confidence threshold on test split as well
    val_probs = pipeline.predict_proba(X_val).max(axis=1)
    test_probs = pipeline.predict_proba(X_test).max(axis=1)
    print(
        f"Confidence stats   -> val min={val_probs.min():.3f}, p05={sorted(val_probs)[int(0.05*len(val_probs))]:.3f}, median={sorted(val_probs)[len(val_probs)//2]:.3f}"
    )
    print(
        f"                      test below threshold ({CONFIDENCE_THRESHOLD:.2f}): "
        f"{sum(p < CONFIDENCE_THRESHOLD for p in test_probs)}/{len(test_probs)}"
    )

    if MESSY_CSV_PATH.exists():
        evaluate_messy_queries(pipeline, MESSY_CSV_PATH, CONFIDENCE_THRESHOLD)

    # Save model and cleaned reference responses per intent (from train split only)
    MODEL_DIR.mkdir(parents=True, exist_ok=True)
    joblib.dump(pipeline, MODEL_PATH)

    ref_by_intent: dict[str, list[str]] = defaultdict(list)
    seen_by_intent: dict[str, set[str]] = defaultdict(set)
    for intent, resp in zip(y_train, r_train):
        if len(ref_by_intent[intent]) < 5 and resp not in seen_by_intent[intent]:
            ref_by_intent[intent].append(resp)
            seen_by_intent[intent].add(resp)

    with RESPONSES_PATH.open("w", encoding="utf-8") as f:
        json.dump(dict(ref_by_intent), f, indent=2, ensure_ascii=False)

    print(f"\nSaved model to {MODEL_PATH} and reference responses ({len(ref_by_intent)} intents) to {RESPONSES_PATH}")


if __name__ == "__main__":
    main()
