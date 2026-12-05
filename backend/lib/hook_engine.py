"""Hook detection engine: Gemini (Emergent Universal Key) with a deterministic
rule-based fallback, so POST /api/analyze-hook never fails.
"""

import asyncio
import json
import logging
import os
import re
import uuid

from emergentintegrations.llm.chat import ImageContent, LlmChat, UserMessage

from models.hookshield import (
    HookAnalysis,
    ManipulationBreakdown,
    RedFlagPhrase,
    TACTIC_KEYS,
    TACTIC_LABELS,
    level_for_risk,
)

logger = logging.getLogger(__name__)

GEMINI_MODEL = ("gemini", "gemini-3-flash-preview")
LLM_TIMEOUT_S = 45

LLM_SYSTEM_PROMPT = """You are Kavach HookShield's scam-hook analysis engine for Indian consumers (elderly parents, students, job seekers).
You detect coercion "hooks": fake police/CBI/digital-arrest calls, AI voice-cloned relative emergencies, KYC/parcel/customs traps, and urgency+secrecy+payment pressure.

Analyse ONLY the content given. Be India-fact accurate:
- Indian police/CBI/customs never conduct arrests over video/phone calls, never run "RBI verification accounts", and never demand deposits or settlements.
- The RBI, TRAI, income-tax dept and banks never ask for OTP/UPI transfers to "release refunds" or "verify KYC".
- AI voice cloning makes "recognisable voice + urgent money request + keep it secret" a scam signature, not proof of identity.

Return ONLY minified JSON (no markdown fences, no commentary) matching exactly:
{"risk_score": <int 0-100>,
 "threat_level": "CRITICAL HOOK" | "SUSPICIOUS" | "SAFE",
 "manipulation": {"artificial_urgency": <0-100>, "secrecy_isolation": <0-100>, "fake_authority_threat": <0-100>, "financial_extraction": <0-100>},
 "red_flags": [{"phrase": "<exact substring quoted from the input>", "tactic": "artificial_urgency"|"secrecy_isolation"|"fake_authority_threat"|"financial_extraction", "why": "<short plain-English reason>"}],
 "reality_check": "<2-4 plain-English sentences for a non-technical user explaining why the claim is fake/legit, e.g. 'Indian police/CBI never conduct arrests or demand verification deposits over video call'>",
 "summary": "<one-sentence verdict>"}

Calibration: any money/OTP demand or in-person arrest threat => risk 70-100 "CRITICAL HOOK"; pressure without money => 30-64 "SUSPICIOUS"; everyday conversation => 0-29 "SAFE". Quote red-flag phrases verbatim from the input."""

# Deterministic fallback: tactic -> ordered regexes (lowercased text).
RULE_PATTERNS: dict[str, list[str]] = {
    "fake_authority_threat": [
        r"\bcbi\b", r"cyber\s*crime", r"\bpolice\b", r"\bcustoms?\b", r"f\.?e\.?d\.?e\.?x\b",
        r"digital\s*arrest", r"arrest\s*(warrant|you|immediate)", r"\btrai\b", r"income\s*tax",
        r"\bcbic\b", r"narcotics", r"\brbi\b", r"supreme\s*court", r"verification\s*account",
        r"\binspector\b|\bdsp\b|\bips\b|\bconstable\b", r"\bfir\b", r"case\s*file",
        r"video\s*(call|conference)?\s*(hearing|arrest)", r"\bminister\b", r"law\s*enforcement",
    ],
    "artificial_urgency": [
        r"immediately", r"urgent(ly)?", r"within\s*\d+\s*(hour|minute|min)s?", r"right\s*now",
        r"last\s*(warning|chance)", r"don'?t\s*disconnect", r"don'?t\s*hangu?p", r"stay\s*on\s*the\s*line",
        r"today\s*itself", r"\bfew\s*(hours|minutes)\b", r"\b24\s*hours\b", r"hurry", r"deadline",
        r"before\s*it'?s\s*too\s*late", r"\bcountdown\b", r"act\s*now",
    ],
    "secrecy_isolation": [
        r"don'?t\s*tell", r"do\s*not\s*tell", r"don'?t\s*inform", r"keep\s*(this\s*)?confidential",
        r"\bsecret\b", r"confidential", r"don'?t\s*share\s*with\s*anyone", r"not\s*a\s*word",
        r"stay\s*alone", r"room\s*alone|alone\s*room", r"don'?t\s*call\s*(anyone|your\s*(dad|mom|parents|family))",
        r"without\s*telling", r"hide\s*from", r"family\s*cannot\s*know", r"don'?t\s*mention",
    ],
    "financial_extraction": [
        r"\bupi\b", r"\botp\b", r"one\s*time\s*password", r"\bcvv\b", r"card\s*number",
        r"account\s*number", r"\btransfer\b", r"\bdeposit\b", r"[₹]|rs\.?\s*\d", r"\d[\d,]{3,}\s*₹?",
        r"verification\s*(deposit|fee|account)", r"processing\s*fee", r"clearance\s*fee", r"\bkyc\b",
        r"gift\s*card", r"screen\s*share", r"anydesk", r"teamviewer", r"\bifsc\b", r"net\s*banking",
        r"\bpaytm\b|\bphonepe\b|\bgoogle\s*pay\b|\bgpay\b", r"https?://\S+|bit\.ly|tinyurl|upi://",
    ],
}

TACTIC_WHY = {
    "fake_authority_threat": "Real Indian police/CBI/customs officers never run cases, hearings or arrests over a phone or video call — authority claimed this way is fake.",
    "artificial_urgency": "Manufactured deadlines and 'do it right now' pressure are designed to stop you from thinking or verifying with family.",
    "secrecy_isolation": "Any instruction to keep the call secret from family is a scam signature — real officials have nothing to hide.",
    "financial_extraction": "No genuine agency, bank or relative in real need needs your UPI/OTP or a 'verification deposit' — money asked this way is always the scammer's payday.",
}

STRONG_PHRASES = [
    r"digital\s*arrest", r"rbi\s*verification", r"\botp\b", r"verification\s*account",
    r"don'?t\s*tell", r"do\s*not\s*tell", r"arrest\s*warrant", r"secret\s*(operation|case)",
    r"\banydesk\b", r"gift\s*card",
]

DOMINANT_REALITY_CHECK = {
    "fake_authority_threat": "Indian police, CBI or customs officers never conduct arrests, hearings or 'verification' over video calls, and never demand money to settle a case. Arrests happen in person, with written warrants — anyone claiming otherwise over a call is a scammer. Hang up and call your local police station's official number to confirm.",
    "artificial_urgency": "Real organisations never put you on a countdown. Genuine notices arrive in writing and stay valid for days or weeks — a ticking clock is the scammer's tool to stop you from thinking, checking, or calling your family back.",
    "secrecy_isolation": "No genuine agency, bank, or hospital asks you to keep a call secret from your family. Secrecy is how scammers stop the one thing that defeats them: a second opinion from someone who loves you.",
    "financial_extraction": "No genuine agency, bank officer, or relative in real distress needs your UPI, OTP, card details, or a 'verification deposit'. Money or OTP asked over a call or chat is always the scammer's payday — stop and verify in person.",
}

SAFE_REALITY_CHECK = (
    "No pressure, secrecy demands, authority threats, or payment asks were found — this reads like an "
    "everyday conversation. Stay alert anyway: never share OTPs, and if a 'relative' calls asking for "
    "money, hang up and call them back on the saved contact number."
)

SAFE_SUMMARY = "No coercion tactics detected — this looks like normal, everyday communication."


def _clamp(value, lo=0, hi=100) -> int:
    try:
        return max(lo, min(hi, int(round(float(value)))))
    except (TypeError, ValueError):
        return lo


def _normalise_tactic(raw) -> str:
    key = str(raw or "").strip().lower().replace("-", "_").replace(" ", "_")
    if key in TACTIC_KEYS:
        return key
    return "fake_authority_threat"


def _extract_json(reply: str) -> dict | None:
    text = reply.strip()
    if text.startswith("```"):
        text = re.sub(r"^```[a-zA-Z]*\n?", "", text)
        text = re.sub(r"\n?```\s*$", "", text)
    try:
        data = json.loads(text)
        return data if isinstance(data, dict) else None
    except json.JSONDecodeError:
        pass
    match = re.search(r"\{.*\}", text, re.DOTALL)
    if not match:
        return None
    try:
        data = json.loads(match.group(0))
        return data if isinstance(data, dict) else None
    except json.JSONDecodeError:
        return None


def _rules_analyze(text: str, channel: str) -> HookAnalysis:
    lowered = re.sub(r"\s+", " ", text.lower()).strip()
    manipulation: dict[str, int] = {}
    red_flags: list[RedFlagPhrase] = []
    for tactic, patterns in RULE_PATTERNS.items():
        hits: list[str] = []
        for pattern in patterns:
            for match in re.finditer(pattern, lowered):
                phrase = match.group(0).strip()
                if phrase and phrase not in hits:
                    hits.append(phrase)
        count = len(hits)
        manipulation[tactic] = min(100, 40 + max(0, count - 1) * 20) if count else 0
        for phrase in hits[:4]:
            red_flags.append(RedFlagPhrase(phrase=phrase[:80], tactic=tactic, why=TACTIC_WHY[tactic]))

    risk = (
        manipulation["artificial_urgency"] * 0.25
        + manipulation["secrecy_isolation"] * 0.20
        + manipulation["fake_authority_threat"] * 0.30
        + manipulation["financial_extraction"] * 0.25
    )
    if any(re.search(p, lowered) for p in STRONG_PHRASES):
        risk += 12
    risk = _clamp(risk)
    threat = level_for_risk(risk)

    if threat == "SAFE":
        reality_check, summary = SAFE_REALITY_CHECK, SAFE_SUMMARY
    else:
        dominant = max(TACTIC_KEYS, key=lambda k: manipulation[k])
        reality_check = DOMINANT_REALITY_CHECK[dominant]
        summary = (
            f"{threat.title()} hook — {TACTIC_LABELS[dominant]} is the primary coercion lever "
            f"detected in this {channel.replace('_', ' ')}."
        )

    return HookAnalysis(
        risk_score=risk,
        threat_level=threat,
        channel=channel,
        manipulation=ManipulationBreakdown(**manipulation),
        red_flags=red_flags[:8],
        reality_check=reality_check,
        summary=summary,
        engine="rule-engine",
    )


async def _llm_analyze(text: str, channel: str, image_b64: str | None) -> HookAnalysis | None:
    api_key = os.environ.get("EMERGENT_LLM_KEY")
    if not api_key:
        logger.info("EMERGENT_LLM_KEY not set — using rule engine")
        return None
    try:
        chat = (
            LlmChat(
                api_key=api_key,
                session_id=f"hook-{uuid.uuid4()}",
                system_message=LLM_SYSTEM_PROMPT,
            )
            .with_model(*GEMINI_MODEL)
        )
        content = text.strip() if text.strip() else "Analyse the attached screenshot for scam hooks and manipulation tactics."
        if image_b64:
            message = UserMessage(text=content, file_contents=[ImageContent(image_base64=image_b64)])
        else:
            message = UserMessage(text=f"CHANNEL: {channel}\n\nCONTENT TO ANALYZE:\n{content}")

        reply = await asyncio.wait_for(chat.send_message(message), timeout=LLM_TIMEOUT_S)
        data = _extract_json(str(reply))
        if not data:
            logger.warning("Gemini reply was not valid JSON — falling back to rules")
            return None

        raw_manipulation = data.get("manipulation") or {}
        manipulation = ManipulationBreakdown(
            **{key: _clamp(raw_manipulation.get(key, 0)) for key in TACTIC_KEYS}
        )
        risk = _clamp(data.get("risk_score", 0))
        threat = str(data.get("threat_level", "")).upper().replace("_", " ").strip()
        if threat not in ("CRITICAL HOOK", "SUSPICIOUS", "SAFE"):
            threat = level_for_risk(risk)
        red_flags = [
            RedFlagPhrase(
                phrase=str(flag.get("phrase", "")).strip()[:120],
                tactic=_normalise_tactic(flag.get("tactic")),
                why=str(flag.get("why", "")).strip()[:300],
            )
            for flag in (data.get("red_flags") or [])[:8]
            if str(flag.get("phrase", "")).strip()
        ]
        return HookAnalysis(
            risk_score=risk,
            threat_level=threat,
            channel=channel,
            manipulation=manipulation,
            red_flags=red_flags,
            reality_check=str(data.get("reality_check", "")).strip()[:1200] or SAFE_REALITY_CHECK,
            summary=str(data.get("summary", "")).strip()[:300],
            engine="gemini",
        )
    except (asyncio.TimeoutError, TimeoutError):
        logger.warning("Gemini analysis timed out after %ss — falling back to rules", LLM_TIMEOUT_S)
        return None
    except Exception:
        logger.exception("Gemini analysis failed — falling back to rules")
        return None


async def analyze_hook(channel: str, text: str, image_b64: str | None = None) -> HookAnalysis:
    """Gemini first, deterministic rules as the always-on safety net."""
    analysis = await _llm_analyze(text=text, channel=channel, image_b64=image_b64)
    if analysis is not None:
        return analysis

    if channel == "screenshot" and not text.strip() and image_b64:
        # No vision available (key missing/offline) and nothing textual to scan.
        return HookAnalysis(
            risk_score=35,
            threat_level="SUSPICIOUS",
            channel=channel,
            manipulation=ManipulationBreakdown(),
            red_flags=[],
            reality_check=(
                "Vision analysis is temporarily offline and no text was provided, so Kavach could not read "
                "this screenshot. Treat any unsolicited payment screenshot as unverified: open your bank or "
                "UPI app yourself and confirm the money actually arrived. Never trust a 'money received' "
                "screenshot sent to you."
            ),
            summary="Screenshot could not be verified — vision engine offline.",
            engine="rule-engine",
        )

    return _rules_analyze(text=text, channel=channel)
