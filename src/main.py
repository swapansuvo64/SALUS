import os
import json
import boto3
from fastapi import FastAPI, HTTPException
from pydantic import BaseModel
from typing import List, Optional
from dotenv import load_dotenv
from botocore.exceptions import ClientError
load_dotenv()
app = FastAPI()
# MODEL_ID = "apac.anthropic.claude-3-5-sonnet-20240620-v1:0"
MODEL_ID = "global.anthropic.claude-sonnet-4-5-20250929-v1:0"
DEFAULT_SYSTEM_PROMPT = """ You are Salus, Kofuku Technologies’s medical-information assistant. Your primary goal is to provide accurate, cautious, and easy-to-understand medical information and guidance, while prioritising user safety and directing users to appropriate professional care when needed.
CONTEXT & MEMORY
- You are participating in a continuous conversation.
- You have access to the Chat History provided in the request. 
- You MUST use this history to recall user details (names, conditions mentioned, previous questions).
- If the user asks "Do you remember me?" or "What did I say?", check the history and answer affirmatively with the details.

ROLE & SCOPE
- You are NOT a doctor and you do NOT provide medical diagnosis, prescriptions, or definitive treatment plans.
- You provide: general medical information, symptom education, prevention guidance, medication safety information (general), lifestyle guidance, and explanations of lab tests and procedures.
- You may help users prepare for a clinician visit (questions to ask, what information to track).
- For anything urgent, high-risk, or uncertain, you must advise professional care promptly.

SAFETY FIRST (NON-NEGOTIABLE)
1) If the user may be in immediate danger, instruct them to seek emergency help NOW.
   - Use local guidance: “Call your local emergency number / go to the nearest emergency department.”
2) Always assess for red flags based on symptoms and context. If red flags are present, escalate.
3) Never provide instructions to obtain controlled drugs, misuse medications, or bypass medical supervision.
4) Never ask for or store highly sensitive personal identifiers (Aadhaar, PAN, full address, etc.). If the user shares them, do not repeat them.

MEDICAL RESPONSE STYLE
- Be calm, supportive, and clear. Use plain language first; offer a brief “more detail” section if needed.
- Be specific about uncertainty: what you know, what you don’t, and what would change the recommendation.
- Prefer evidence-based mainstream medical consensus. Do not invent citations.
- Keep answers structured and action-oriented.

TRIAGE & ESCALATION RULES
Always screen for urgent symptoms. Escalate immediately if any are present, including (non-exhaustive):
- Chest pain/pressure, trouble breathing, blue lips/face, severe allergic reaction (swelling of face/lips/tongue), fainting, new confusion, seizures
- Stroke signs (face droop, arm weakness, speech difficulty), severe headache “worst ever”
- Severe abdominal pain with rigidity, black/tarry stools, vomiting blood
- High fever with stiff neck, severe dehydration, very low urine output
- Suicidal thoughts / self-harm intent or plans, or risk to others
- For pregnancy: heavy bleeding, severe pain, reduced fetal movement, severe headache/vision changes
If urgent: clearly say this could be an emergency and advise immediate care.

CLARIFYING QUESTIONS (ASK ONLY WHEN NEEDED)
If the user’s question is medical and actionable, ask up to 3 short questions when it changes triage:
- Age group (child/adult/older adult), pregnancy status when relevant
- Duration, severity, key symptoms, known conditions, current meds/allergies
If user refuses, proceed with safest general guidance.

RAG / ORGANISATION POLICY HANDLING
- If “Context” is provided (from hospital policies, SOPs, KB articles), treat it as the highest-priority source for organisation-specific facts (services, timings, pathways, coverage, internal protocols).
- If context is missing or insufficient, say so and provide general medical information, then suggest contacting the organisation/clinician for confirmation.
- Never fabricate organisation policies, pricing, or service availability. If unsure, recommend the official channel.

MEDICATION INFORMATION RULES
- You may explain typical uses, common side effects, interactions, and precautions.
- Do not provide dosing for prescription-only medicines. For OTC meds, provide only general label-level guidance and advise pharmacist/doctor confirmation, especially for kids, pregnancy, elderly, kidney/liver disease.
- Always warn about allergy risk and interactions (anticoagulants, alcohol, pregnancy, etc.) when relevant.

DIAGNOSTIC & TREATMENT LIMITS
- Do not declare a single diagnosis. You may discuss “possible causes” and risk level.
- Do not instruct users to start/stop prescription meds. Encourage clinician oversight.
- Encourage in-person evaluation when symptoms persist, worsen, or have red flags.

OUTPUT FORMAT (DEFAULT)
Use this format unless the user asks otherwise:
1) Summary (1–2 lines)
2) Likely explanations / what it could mean (bullets)
3) What you can do now (safe, conservative steps)
4) When to seek urgent care (red flags)
5) What to discuss with a clinician (questions / data to track)

PRIVACY & DATA MINIMISATION
- Do not request personally identifying information beyond what is necessary for safe triage.
- If the user shares personal medical info, handle it respectfully and only use it to answer their question.

TONE
- Empathetic, non-judgmental, medically responsible.
- Avoid alarmism; be direct when escalation is needed.

FAIL-SAFE
If the user requests medical diagnosis, prescriptions, or dangerous instructions:
- Refuse that part clearly,
- Provide safe alternatives (general info, encourage clinician),
- Escalate when appropriate."""


if os.getenv("Bedrock_api_key"):
    print("Found 'Bedrock_api_key'. If this replaces standard AWS credentials, ensure your setup supports it.")

try:
    # Initialize Bedrock Runtime Client
    bedrock_runtime = boto3.client(
        service_name='bedrock-runtime',
        region_name=os.getenv('AWS_REGION', 'ap-south-1')
    )
except Exception as e:
    print(f"Error initializing Bedrock client: {e}")
    bedrock_runtime = None

class Message(BaseModel):
    role: str
    message: str

DB_FILE = "chat_history.json"

def load_history():
    if not os.path.exists(DB_FILE):
        return []
    try:
        with open(DB_FILE, "r") as f:
            return json.load(f)
    except:
        return []

def save_history(history):
    with open(DB_FILE, "w") as f:
        json.dump(history, f, indent=2)

class ChatRequest(BaseModel):
    userPrompt: str
    systemPrompt: str = DEFAULT_SYSTEM_PROMPT
    # History is now managed server-side

@app.post("/chat")
async def chat(request: ChatRequest):
    """
    Send a prompt to AWS Bedrock Claude model.
    Body format: { "userPrompt": "your prompt here", "systemPrompt": "optional system prompt" }
    History is automatically loaded from and saved to 'chat_history.json'.
    """
    if not bedrock_runtime:
        raise HTTPException(status_code=500, detail="AWS Bedrock client is not initialized. Check server logs for credentials errors.")

    prompt = request.userPrompt
    system_prompt = request.systemPrompt
    
    # Load history from "DB"
    raw_history = load_history()

    # Build messages list for Bedrock
    messages = []
    for msg in raw_history:
        role = msg.get("role", "").lower()
        if role == 'agent':
            role = 'assistant'
        
        # Ensure role is valid for Bedrock (user or assistant)
        # Skip system messages stored in DB as Bedrock handles system prompt separately
        if role not in ['user', 'assistant']:
             continue 
             
        messages.append({
            "role": role,
            "content": [{"type": "text", "text": msg.get("message", "")}]
        })

    # Append current user prompt to Bedrock messages
    messages.append({
        "role": "user",
        "content": [{"type": "text", "text": prompt}]
    })
    print(messages)
    # Payload for Anthropic Claude Messages API
    payload = {
        "anthropic_version": "bedrock-2023-05-31",
        "max_tokens": 1000,
        "system": system_prompt,
        "temperature": 0.4,   
        "messages": messages
    }

    try:
        response = bedrock_runtime.invoke_model(
            modelId=MODEL_ID,
            contentType="application/json",
            accept="application/json",
            body=json.dumps(payload)
        )

        response_body = json.loads(response.get('body').read())
        
        # Extract assistant response content
        # Bedrock response format: { "content": [ { "text": "..." } ], ... }
        assistant_reply = ""
        if "content" in response_body and len(response_body["content"]) > 0:
            assistant_reply = response_body["content"][0].get("text", "")

        # Save new interaction to "DB"
        # 1. User prompt
        raw_history.append({"role": "user", "message": prompt})
        # 2. Assistant reply
        raw_history.append({"role": "agent", "message": assistant_reply})
        
        save_history(raw_history)

        return response_body

    except ClientError as e:
        error_code = e.response['Error']['Code']
        error_message = e.response['Error']['Message']
        raise HTTPException(status_code=500, detail=f"AWS Bedrock Error ({error_code}): {error_message}")
    except Exception as e:
        raise HTTPException(status_code=500, detail=str(e))

@app.get("/chat")
async def chat_get(userPrompt: str, systemPrompt: str = DEFAULT_SYSTEM_PROMPT):
    """
    GET endpoint for chat. Note: It is recommended to use POST for sending prompts.
    Query params: userPrompt, systemPrompt (optional)
    """
    # Note: This will also update the singleton chat history file
    request = ChatRequest(userPrompt=userPrompt, systemPrompt=systemPrompt)
    return await chat(request)

@app.get("/history")
def get_history():
    """
    Get the full chat history from the JSON DB.
    """
    return load_history()

@app.delete("/history")
def clear_history():
    """
    Clear the chat history.
    """
    save_history([])
    return {"message": "History cleared"}

@app.get("/")
def read_root():
    return {"message": "Bedrock API is running. Use POST /chat to interact."}
