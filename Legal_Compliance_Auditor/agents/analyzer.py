import os
from dotenv import load_dotenv
from google import genai

load_dotenv()

api_key = os.getenv("GOOGLE_API_KEY")
client = genai.Client(api_key=api_key) if api_key else None


def _fallback_report(text):
    cleaned_text = (text or "").replace("\n", " ").strip()
    cleaned_text = " ".join(cleaned_text.split())
    sentences = [s.strip() for s in cleaned_text.split(".") if s.strip()]
    key_points = sentences[:5]
    text_preview = cleaned_text[:4000]

    if key_points:
        key_points_section = "\n".join([f"- {point.strip()}." for point in key_points])
    else:
        key_points_section = "- No clear legal clauses were extracted from the uploaded document."

    return f"""# LEGAL COMPLIANCE AUDIT REPORT

## 1. SUMMARY
The document was processed locally because the Gemini API was unavailable at the time of analysis. The uploaded text was reviewed for its main legal themes and compliance implications.

## 2. KEY LEGAL SECTIONS
{key_points_section}

## 3. COMPLIANCE REQUIREMENTS
- Review the document against internal policies, procedures, and applicable legal obligations.
- Confirm that any rights, restrictions, or obligations described in the document are reflected in operational controls.
- Maintain records of review and approval for compliance evidence.

## 4. POSSIBLE RISKS
- Incomplete review of the document may create regulatory or contractual exposure.
- Failure to map legal obligations to internal controls may cause avoidable compliance issues.

## 5. RECOMMENDATIONS
- Review the document carefully with legal counsel or compliance personnel.
- Link each legal requirement to a responsible owner and control process.
- Store the source document and review notes for auditability.

### Source Preview
{text_preview}
"""


def analyze_document(text):

    prompt = f"""
You are a Legal Compliance Auditor.

Analyze the following legal document.

Generate a report containing:

1. Summary
2. Key Legal Sections
3. Compliance Requirements
4. Possible Risks
5. Recommendations

Document:

{text[:12000]}
"""

    if not client:
        return _fallback_report(text)

    try:
        response = client.models.generate_content(
            model="gemini-3.6-flash",
            contents=prompt
        )
        answer = response.text.strip()
        if answer:
            return answer
    except Exception as exc:
        print(f"Gemini report generation failed, using fallback: {exc}")

    return _fallback_report(text)