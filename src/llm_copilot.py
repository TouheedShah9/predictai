import requests
import json

OLLAMA_URL = "http://127.0.0.1:11434/api/generate"
MODEL_NAME = "phi3:mini"


def generate_maintenance_report(prediction_result: dict) -> str:
    """
    Takes the structured output from /predict (prediction, confidence,
    explanation, anomaly_detection) and generates a natural-language
    maintenance recommendation using a local LLM.

    Falls back to a template-based report if Ollama is unavailable,
    per the master plan's cost-discipline requirement (rule 8).
    """
    prompt = f"""You are a maintenance engineering assistant. Based on the following bearing vibration analysis, write a short, clear, actionable maintenance recommendation (3-4 sentences). Be specific and grounded strictly in the data provided. Do not invent details not present below.

Prediction: {prediction_result['prediction']}
Confidence: {prediction_result['confidence']:.1%}
Low confidence flag: {prediction_result['low_confidence_flag']}
Top contributing features: {[e['feature'] for e in prediction_result['explanation'][:3]]}
Anomaly detected (unsupervised check): {prediction_result['anomaly_detection']['is_anomaly']}

Maintenance recommendation:"""

    try:
        response = requests.post(
            OLLAMA_URL,
            json={"model": MODEL_NAME, "prompt": prompt, "stream": False},
            timeout=30
        )
        response.raise_for_status()
        result = response.json()
        return result.get("response", "").strip()

    except (requests.exceptions.RequestException, requests.exceptions.Timeout) as e:
        # Free, zero-cost fallback per rule 8 -- template-based report, no LLM needed
        return generate_template_report(prediction_result)


def generate_template_report(prediction_result: dict) -> str:
    """Template-based fallback report generator -- no LLM, no API cost, always available."""
    pred = prediction_result['prediction']
    conf = prediction_result['confidence']
    is_anomaly = prediction_result['anomaly_detection']['is_anomaly']
    low_conf = prediction_result['low_confidence_flag']

    if pred == "Normal" and not is_anomaly:
        return (f"Bearing condition assessed as Normal with {conf:.1%} confidence. "
                f"No anomalies detected. No maintenance action required at this time. "
                f"Continue routine monitoring.")

    urgency = "immediate inspection recommended" if pred != "Normal" else "monitor closely"
    confidence_note = " Note: prediction confidence is below the reliability threshold; verify with additional sensor readings." if low_conf else ""

    return (f"Bearing condition assessed as {pred} with {conf:.1%} confidence. "
            f"{'An anomaly was also flagged by independent unsupervised detection. ' if is_anomaly else ''}"
            f"Recommendation: {urgency}.{confidence_note}")


if __name__ == "__main__":
    # Test with a sample prediction result
    sample_result = {
        "prediction": "Outer Race Fault",
        "confidence": 1.0,
        "low_confidence_flag": False,
        "explanation": [
            {"feature": "rms", "shap_value": 0.26, "direction": "toward"},
            {"feature": "spectral_energy", "shap_value": 0.23, "direction": "toward"},
            {"feature": "kurtosis", "shap_value": 0.21, "direction": "toward"}
        ],
        "anomaly_detection": {"reconstruction_error": 1.2, "threshold": 0.49, "is_anomaly": True}
    }

    print("Attempting LLM-generated report...")
    report = generate_maintenance_report(sample_result)
    print("\n--- Maintenance Report ---")
    print(report)