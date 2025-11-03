import os
import json
import logging
from typing import Dict, Any, List, Optional
from io import BytesIO
from dotenv import load_dotenv
from langchain_google_genai import ChatGoogleGenerativeAI
import re
import pandas as pd

from docx import Document  # python-docx must be installed

# Import the LLM logger
from .llm_logger import log_llm_response

# Load .env and configure logging
load_dotenv()
logging.basicConfig(level=logging.INFO)

# ------------------------
# Helper: Initialize LLM
# ------------------------
def init_llm():
    api_key = os.getenv("GOOGLE_API_KEY")
    if not api_key:
        logging.warning("[POST-MEETING] GOOGLE_API_KEY not found. Using fallback output.")
        return None
    model_name = os.getenv("LLM_MODEL", "gemini-2.0-flash")
    try:
        llm = ChatGoogleGenerativeAI(
            model=model_name,
            google_api_key=api_key,
            temperature=0.0
        )
        logging.info("[POST-MEETING] LLM initialized | model='%s'", model_name)
        return llm
    except Exception as e:
        logging.error("[POST-MEETING] Failed to init LLM: %s", e)
        return None

# ------------------------
# Helper: Transcript Readers (.txt / .docx)
# ------------------------
def extract_text_from_docx_bytes(data: bytes) -> str:
    """Return plain text from a .docx byte stream. Requires python-docx.

    Falls back to empty string if library unavailable or parsing fails.
    """
    try:
        doc = Document(BytesIO(data))
        parts: List[str] = []
        for p in doc.paragraphs:
            if p.text:
                parts.append(p.text)
        # include simple table text
        for t in getattr(doc, "tables", []):
            for row in t.rows:
                parts.append("\t".join(cell.text for cell in row.cells))
        return "\n".join(parts)
    except Exception as e:
        logging.error("[POST-MEETING] Failed to parse .docx: %s", e)
        return ""

# ------------------------
# Helper: Normalize Speaker Names
# ------------------------
def normalize_speaker_names(items: List[str]) -> List[str]:
    pattern = re.compile(r"^[A-Z][A-Za-z'\-]+(?:\s+[A-Z][A-Za-z'\-]+){0,2}$")
    cleaned: List[str] = []
    seen = set()
    for s in items or []:
        if not isinstance(s, str):
            continue
        s2 = re.sub(r"[^A-Za-z'\-\s]", " ", s)
        s2 = re.sub(r"\s+", " ", s2).strip()
        if not s2:
            continue
        s2 = " ".join(w[:1].upper() + w[1:] for w in s2.split())
        if pattern.fullmatch(s2) and s2 not in seen:
            seen.add(s2)
            cleaned.append(s2)
    return cleaned

def sanitize_mom_markdown_table(md: str) -> str:
    """Normalize LLM MoM output to a stable Markdown table that Streamlit renders.
    Removes forced header row.
    """
    if not isinstance(md, str):
        return ""

    s = md.strip()

    # strip code fences
    if s.startswith("```"):
        s = s.split("\n", 1)[-1] if "\n" in s else ""
    if s.endswith("```"):
        s = s.rsplit("\n", 1)[0]
    s = s.strip()

    # left-trim lines
    lines = [ln.lstrip() for ln in s.splitlines()]

    # remove any non-table lines at start
    while lines and not lines[0].startswith("|"):
        lines.pop(0)
    if not lines:
        return s

    # remove '- None' and <br> tags
    cleaned_lines = []
    for ln in lines:
        ln = ln.replace("<br>", "\n")
        if ln.strip() != "- None":
            cleaned_lines.append(ln)
    
    return "\n".join(cleaned_lines).strip()


def read_transcript_bytes(filename: str, content: bytes) -> str:
    """Decode uploaded file bytes to plain text.

    Supports:
    - .txt (utf-8/utf-16/latin-1 fallback)
    - .docx (via python-docx)
    """
    name = (filename or "").lower()
    if name.endswith(".docx"):
        return extract_text_from_docx_bytes(content)
    # default treat as text
    for enc in ("utf-8", "utf-16", "latin-1"):
        try:
            return content.decode(enc)
        except Exception:
            continue
    return ""

# ------------------------
# New: Speaker Extraction via LLM
# ------------------------
async def extract_speakers_llm(transcript: str) -> List[str]:
    """
    Use the configured LLM to extract DISTINCT human speaker names from a raw transcript.

    Returns a list of names (strings). If the LLM/key is unavailable, returns an empty list.
    """
    llm = init_llm()
    if not llm:
        return []
        
    # Prepare metadata for logging
    metadata = {
        'stage': 'speaker_extraction',
        'model': os.getenv("LLM_MODEL", "gemini-2.0-flash"),
        'transcript_length': len(transcript),
        'timestamp': pd.Timestamp.utcnow().isoformat()
    }

    system_instructions = (
        "You extract ONLY human speaker names from meeting transcripts. "
        "Return STRICT JSON with a single key 'speakers' containing an array of distinct names. "
        "Guidelines: Names are 1-3 words, capitalized properly. Exclude roles/titles (e.g., 'Manager'), "
        "exclude generic words, timestamps, and acronyms. If unsure, omit. "
        "CRITICAL: If a speaker is referred to with both first and last name, "
        "return the FULL multi-word name (e.g., 'Priya Sharma'), not split parts."
    )

    user_prompt = (
        "Transcript:\n" + transcript +
        "\n\nOutput JSON schema (no prose, no code fences): {\"speakers\": [\"Name\", ...]}"
    )

    try:
        # Combine system instructions and user prompt
        full_prompt = system_instructions + "\n\n" + user_prompt
        
        # Call the LLM
        msg = await llm.ainvoke(full_prompt)
        content = getattr(msg, "content", "").strip()
        
        # Log the response
        log_llm_response(
            prompt=full_prompt,
            response=content,
            metadata=metadata
        )
        if not content:
            return []
        try:
            data = json.loads(content)
            speakers = data.get("speakers", [])
            # Post-process: ensure unique strings, strip whitespace, remove empties
            unique = []
            seen = set()
            for s in speakers:
                if not isinstance(s, str):
                    continue
                name = s.strip()
                if not name:
                    continue
                if name not in seen:
                    seen.add(name)
                    unique.append(name)
            return normalize_speaker_names(unique)
        except Exception:
            # If model did not return JSON, try to salvage simple comma/newline separated names
            rough = [p.strip() for p in content.replace("\n", ",").split(",")]
            return normalize_speaker_names(rough)
    except Exception:
        return []

# ------------------------
# Core Analyzer Function
# ------------------------
async def analyze_transcript_text(
    transcript: str,
    speaker_tags: Dict[str, str],
    discovery_plan: Dict[str, Any],
    sow_text: str
) -> Dict[str, Any]:
    """
    Analyze transcript using five specialized prompts. Aggregates results with robust fallbacks.
    """
    llm = init_llm()

    async def call_llm_json(prompt_text: str, metadata: Optional[Dict[str, Any]] = None) -> Any:
        try:
            # Prepare metadata for logging
            metadata = metadata or {}
            metadata.update({
                'stage': 'post_meeting_analysis',
                'model': os.getenv("LLM_MODEL", "gemini-2.0-flash"),
                'timestamp': pd.Timestamp.utcnow().isoformat()
            })
            
            # Call the LLM
            msg_loc = await llm.ainvoke(prompt_text)
            content_loc = getattr(msg_loc, "content", "").strip()
            
            # Log the response
            log_llm_response(
                prompt=prompt_text,
                response=content_loc,
                metadata=metadata
            )
            if not content_loc:
                return None
            # Try direct JSON
            try:
                return json.loads(content_loc)
            except Exception:
                pass

            # Strip common code-fence wrappers
            cleaned = content_loc
            if cleaned.startswith("```"):
                # remove first fence line
                cleaned = cleaned.split("\n", 1)[-1]
            if cleaned.endswith("```"):
                cleaned = cleaned.rsplit("\n", 1)[0]
            cleaned = cleaned.strip()

            # Try JSON after cleaning
            try:
                return json.loads(cleaned)
            except Exception:
                # Try to find a JSON object within the text
                start = cleaned.find("{")
                end = cleaned.rfind("}")
                if start != -1 and end != -1 and end > start:
                    inner = cleaned[start:end+1]
                    try:
                        return json.loads(inner)
                    except Exception:
                        pass
                return content_loc
        except Exception as e:
            logging.error("[POST-MEETING] LLM call failed: %s", e)
            return None

    transcript_block = transcript
    
    # Convert SOW to JSON format if it's not already
    try:
        if isinstance(sow_text, str) and (sow_text.startswith('{') or sow_text.startswith('[')):
            # If it looks like JSON, parse and re-serialize to ensure valid JSON
            sow_json = json.loads(sow_text)
            sow_block = json.dumps(sow_json, ensure_ascii=False, indent=2)
        else:
            # If it's plain text, create a simple JSON structure
            sow_block = json.dumps({"sow_text": sow_text}, ensure_ascii=False, indent=2)
    except (json.JSONDecodeError, TypeError):
        # Fallback to plain text if conversion fails
        sow_block = json.dumps({"sow_text": str(sow_text)}, ensure_ascii=False, indent=2)
    
    # Ensure discovery_plan is properly formatted JSON
    if not isinstance(discovery_plan, (dict, list)):
        try:
            discovery_plan = json.loads(str(discovery_plan))
        except (json.JSONDecodeError, TypeError):
            discovery_plan = {"discovery_plan": str(discovery_plan)}
    
    discovery_block = json.dumps(discovery_plan, ensure_ascii=False, indent=2)
    speaker_tags_block = json.dumps(speaker_tags, ensure_ascii=False, indent=2)

    aggregated: Dict[str, Any] = {
        "mom": "",
                    "on_track_topics": [],
                    "off_track_topics": [],
                    "provisional_user_stories": [],
                    "open_topics": []
                }

    if llm:
        logging.info("[POST-MEETING] Starting LLM analysis with 5 specialized prompts...")
        
        # 1) MoM
        logging.info("[POST-MEETING] Processing MoM prompt...")
        mom_prompt = f"""
        You are an expert **Business Analyst and Minute Taker** specializing in extracting structured, concise meeting summaries from technical transcripts. Your sole task is to generate the Minutes of Meeting (MOM) as a **VALID GitHub-Flavored Markdown table** with the exact structure and content demonstrated in the example below.

        **Goal:** Extract the most critical discussion points and action items, strictly adhering to the specified formatting rules.

        **Input Structure:**
        1.  `Transcript:` (The meeting discussion text)
        2.  `Speaker Tags (name->role):` (A map of names to their roles, e.g., {{"Mohamed Wafik": "KRH", "Kishor Goswami": "WarpDrive"}})
        3.  `Discovery Plan / SOW:` (Optional context for domain knowledge)

        **Output Constraints & Formatting Rules:**

        1.  **Format:** Output **ONLY** the single Markdown table. Do not include any titles, introductory text, prose, or code fences (e.g., ` ```markdown `).
        2.  **Columns:** Use exactly **TWO** columns: **Key** and **Value**.
        3.  **Rows:** The table must contain **EXACTLY** these 6 rows, in this precise order:
            * **Date** (Infer if not explicit)
            * **Agenda** (Extract the core topic of the meeting)
            * **Attendees**
            * **Organizer** (The client/company/team who organized the meeting. Identify from the transcript context - look for the main client or hosting organization)
            * **Key Discussions**
            * **Action Items:**
        4.  **Attendees:** Extract names only from the `Speaker Tags` input. List them as comma-separated: `Name 1 (Role), Name 2 (Role), ...`. **Do NOT** add, omit, reorder, or abbreviate names. If `Speaker Tags` is empty, infer attendees from the transcript and list them as `Name 1, Name 2, ...`.

        5. **Key Discussions: Executive Process and System Synthesis**

        **Role Conditioning & Style Replication (MANDATORY):** Assume the role of a professional **Executive Editor** preparing official Minutes of Meeting (MOM). Your final output **MUST** strictly adhere to a high-level, organized, and deeply professional format, focusing on defining core concepts, processes, and strategic requirements.

        *****STRICT FORMAT AND CONTENT EXCLUSION (MUST ADHERE):***
        1.  **DO NOT USE PARAGRAPHS:** **You are strictly prohibited** from summarizing the content in a flowing paragraph structure. The use of a paragraph (three or more consecutive sentences without a line break or bullet point) will be considered a failure to adhere to the required format.
        2.  **EXCLUSION OF SUB-HEADERS:** You must **NOT** use any previous sub-headers (Context & Background, Main Discussion Points, etc.).
        3.  **CONTENT EXCLUSION:** **EXCLUDE** all non-substantive, informal, or administrative points (technical troubleshooting, small talk, scheduling).

        **Output Structure: Dynamic Conceptual Breakdown (6-10 Points)**
        Generate a minimum of **6 distinct key discussion points** and a maximum of **10 distinct key discussion points** to ensure comprehensive thematic coverage. Each point must represent a single, significant, and distinct conceptual topic.

        For each point, use the following structure, **synthesizing** all relevant details into a cohesive block that **ONLY** uses bulleted lists and short, defining sentences:

        **[Key Discussion Topic Title: Broad, Professional, and Conceptual Header (e.g., Project Scope and Deliverables, Q3 Marketing Strategy Review)]**
        [Start with a single, short **Contextual Sentence** defining the topic. **Immediately transition** to the Core Content.]

        **Required Content Focus and Structuring (MUST be extracted and defined in detail):**
        * **MANDATORY STRUCTURING:** The Core Content **MUST** be presented using concise **bullet points** to delineate steps, requirements, criteria, goals, and lists.
        * **Thematic Focus:** Ensure the final output covers the following universal categories, dedicating separate points where necessary for detail:
            1.  **Process/Workflow Definition:** Review or definition of any operational workflow, phased plan, or sequence of steps.
            2.  **Strategic Goals & Objectives:** Core business aims, growth targets, or strategic directions discussed.
            3.  **Technical/System Requirements:** Definition of any needed tools, system functionality, integration points, or required technical data.
            4.  **Key Definitions & Terminology:** Clarification of specialized terms, metrics, or internal nomenclature.
            5.  **Constraints & Roadblocks:** Specific challenges, limitations, dependencies, or risks identified.
            6.  **Success Metrics & Criteria:** Definition of how success or acceptance will be measured (e.g., user criteria, performance metrics).

        **Formatting Constraints:**
        * Use **bold text** only for the **Topic Header** and for key terms defined within the text.
        * The output must be easily parsed as a list of structured definitions, prioritizing data accuracy and detail.

        6. **Action Items: Mandatory Extraction and Assignment**

        **CRITICAL EXTRACTION AND CONVERSION (MUST ADHERE):**
        Your task is to **aggressively extract and formally assign** all commitments, goals, and follow-up steps. If a **decision or goal** is clearly stated but an individual owner is missing, **assign the action to the relevant team** (e.g., **KRH Team** or **WarpDrive Team**).

        Extract and list **ALL** action items from the discussion. Look for:
        * **Tasks assigned to specific teams/individuals** (e.g., "WarpDrive Team will implement...")
        * **Decisions/Goals requiring follow-up actions** (e.g., "AI aims to automate...") — These MUST be converted into a formal action item with an owner.
        * Any items marked with action verbs (e.g., "need to," "will," "should").
        * Deadlines or time-sensitive items.

        **Format each action item as follows (Mandatory):**
        * Start with the responsible team/individual in bold (e.g., **WarpDrive Team:**)
        * Follow with a clear, specific, actionable step (e.g., "Automate the discovery of countries of performance.")
        * End with a period (.).
        * **Separate multiple action items** with a semicolon and space (; ).

        **Example of Conversion (Crucial for Adherence):**
        * *If the transcript says:* "The team aims to automate the discovery of countries of performance using AI."
        * *You must generate:* **WarpDrive Team:** Automate the discovery of countries of performance using AI to avoid manual work.

        If, after this rigorous extraction, absolutely no discernible commitments or follow-up actions can be found, include: "No specific action items identified. Follow up on key decisions above."
        ---

        ### Few-Shot Example (Crucial for adherence)

        **Input Context (Example from image provided):**
        * *Date:* Oct 1, 2025
        * *Agenda:* KRH<WD: CR Enhancements Demo
        * *Attendees/Tags:* Client Team: John Smith, Sarah Johnson, Mike Brown; Service Provider: Alex Chen, Priya Patel
        * *Organizer:* Client Team

        | Key | Value |
        | :--- | :--- |
        | **Date** | Oct 1, 2025 |
        | **Agenda** | KRH<WD: CR Enhancements Demo |
        | **Attendees** | John Smith (Client), Sarah Johnson (Client), Mike Brown (Client), Alex Chen (Service Provider), Priya Patel (Service Provider) |
        | **Organizer** | Client Team |
        | **Key Discussions** | **CR Enhancements Demo:** Kishor provided a comprehensive demo of the following features: **File Upload Functionality** - Demonstrated the file upload capability, including the new "Client Debrief File" upload field under Lost Reason Description (Non-Mandatory). **Opportunity Scoring Matrix** - Showcased the manual opportunity scoring feature, with emphasis on data retention requirements. **Submission Document Upload** - Introduced a new picklist value "Price Proposal" for the upload functionality. **Key Decisions:** File upload functionality will be moved to UAT after incorporating feedback. Opportunity calculation data must be retained during and after calculation. New picklist value "Price Proposal" will be added to the Submission Document Upload functionality. |
        | **Action Items** | **WarpDrive Team:** Add the Notes in the right side of the opportunity page, below Quotes and Contact Roles; **WarpDrive Team:** Add one more file upload field under the Lost Reason Description, Name: "Client Debrief File" (Non Mandatory); **KRH Team:** In the opportunity scoring matrix, calculation data has to be retained during and after calculation; **WarpDrive Team:** The opportunity closing reminder email will be sent to everyone who is in the team of that opportunity; **WarpDrive Team:** Add one more Picklist in the Submission Document Upload functionality > "Price Proposal" (The uploaded file name will be renamed as per the opportunity). |

        ---

        ### Task Start

        Now, using the following input blocks, generate the MOM table **only**:

        Transcript: {transcript_block}
        Speaker Tags (name->role): {speaker_tags_block}
        Discovery Plan (for context): {discovery_block}
        SOW (for context): {sow_block}
        """

        try:
            # Call the LLM with the MOM prompt
            logging.info("[POST-MEETING] Sending MOM prompt to LLM...")
            mom_out = await call_llm_json(mom_prompt)
            
            # Process the response
            if isinstance(mom_out, dict):
                # If we got a dictionary, extract the MOM content
                mom_content = mom_out.get("mom", "")
                if not mom_content and "Action Items" in mom_out:
                    # Handle case where action items are in a separate field
                    mom_content = "\n".join(f"{k}: {v}" for k, v in mom_out.items() if v)
                aggregated["mom"] = sanitize_mom_markdown_table(str(mom_content))
            elif isinstance(mom_out, str):
                # If we got a string, use it directly
                aggregated["mom"] = sanitize_mom_markdown_table(mom_out)
                
            # Add debug logging
            logging.info(f"[POST-MEETING] MoM result type: {type(mom_out).__name__}")
            if isinstance(mom_out, dict):
                logging.info(f"[POST-MEETING] MoM keys: {list(mom_out.keys())}")
            logging.info(f"[POST-MEETING] MoM result length: {len(aggregated['mom'])} chars")
            
            # Ensure action items are present and unique
            action_items_section = None
            
            # First, try to find action items in the existing MOM
            if "Action Items" in aggregated["mom"] or "action items" in aggregated["mom"].lower():
                # Extract the existing action items section
                start_idx = aggregated["mom"].lower().find("action items")
                if start_idx != -1:
                    action_items_section = aggregated["mom"][start_idx:]
            
            # If no action items found or they look generic, extract fresh ones
            if not action_items_section or any(term in action_items_section.lower() 
                                            for term in ["no specific action items", "no action items", "not mentioned"]):
                logging.warning("[POST-MEETING] No valid action items found in MOM output, extracting fresh ones...")
                # More specific prompt for action item extraction
                action_items_prompt = f"""
                Analyze the following meeting transcript and extract ALL action items mentioned.
                
                FOR EACH ACTION ITEM, include:
                1. **Responsible Party:** [Team/Person name]
                2. **Action:** [Specific task to be done]
                3. **Context:** [Why this is needed, 1-2 sentences]
                4. **Deadline/Due Date:** [If mentioned, otherwise state "Not specified"]
                
                IMPORTANT:
                - Be specific and include all relevant details
                - If no clear action items are found, say "No specific action items were identified in the meeting."
                - Do not include generic or implied actions
                - Focus on concrete, actionable items with clear owners
                
                Meeting Transcript:
                {transcript_block}
                
                Format your response as a markdown list with clear sections for each action item.
                """
                try:
                    logging.info("[POST-MEETING] Extracting action items with specific prompt...")
                    action_items = await call_llm_json(action_items_prompt)
                    
                    if action_items:
                        if isinstance(action_items, dict):
                            # If we got a dict, try to extract text from it
                            action_items = action_items.get('action_items', '') or str(action_items)
                        
                        if action_items and isinstance(action_items, str):
                            # Clean up the response
                            action_items = action_items.strip()
                            
                            # Remove any markdown code blocks if present
                            if action_items.startswith('```') and '```' in action_items[3:]:
                                action_items = action_items.split('```')[1].strip()
                            
                            # Ensure we don't have duplicate headers
                            if action_items.lower().startswith('action items'):
                                action_items = action_items[action_items.find('\n')+1:].strip()
                            
                            # Format action items for table cell
                            formatted_action_items = action_items.replace("\n", "<br>")
                            
                            # Find the end of the table (before any trailing newlines)
                            mom_lines = aggregated["mom"].rstrip('\n').split('\n')
                            
                            # Find the last row of the table
                            last_row_idx = -1
                            for i, line in enumerate(mom_lines):
                                if line.strip().startswith('|') and '---' not in line:
                                    last_row_idx = i
                            
                            if last_row_idx >= 0:
                                # Check if Action Items row already exists
                                action_items_found = False
                                for i, line in enumerate(mom_lines):
                                    if '| **Action Items** |' in line:
                                        # Update existing Action Items row
                                        mom_lines[i] = f"| **Action Items** | {formatted_action_items} |"
                                        action_items_found = True
                                        break
                                
                                if not action_items_found:
                                    # Add new Action Items row before the table end
                                    mom_lines.insert(last_row_idx + 1, f"| **Action Items** | {formatted_action_items} |")
                                
                                # Rebuild the MOM with updated action items
                                aggregated["mom"] = '\n'.join(mom_lines)
                                logging.info("[POST-MEETING] Updated Action Items in MOM table")
                            
                            logging.info("[POST-MEETING] Action items processed")
                        else:
                            logging.warning("[POST-MEETING] No valid action items text extracted")
                            # Add empty action items to the table
                            self._update_mom_table(aggregated, "Action Items", "No specific action items were identified in the meeting.")
                    else:
                        logging.warning("[POST-MEETING] No action items found in LLM response")
                        # Add empty action items to the table
                        self._update_mom_table(aggregated, "Action Items", "No specific action items were identified in the meeting.")
                        
                except Exception as ai_err:
                    logging.error(f"[POST-MEETING] Failed to extract action items: {ai_err}", exc_info=True)
                    # Add error message to the table
                    self._update_mom_table(aggregated, "Action Items", "Error: Could not extract action items due to an internal error.")
                    
        except Exception as e:
            logging.error(f"[POST-MEETING] MoM prompt failed: {e}")
            # Provide a fallback MOM with just the action items if possible
            try:
                action_items_prompt = f"""
                Extract ONLY the action items from the following meeting transcript.
                Format each action item as follows:
                - **Responsible Team/Person:** [Who is responsible]
                - **Action:** [What needs to be done]
                - **Deadline:** [When it's due, if mentioned]
                
                Transcript: {transcript_block}
                """
                action_items = await call_llm_json(action_items_prompt)
                if action_items and isinstance(action_items, str):
                    aggregated["mom"] = "**Action Items:**\n" + action_items
                    logging.info("[POST-MEETING] Created fallback MOM with action items only")
                else:
                    aggregated["mom"] = "**Action Items:**\n- No specific action items were identified in the meeting."
            except Exception as ai_err:
                logging.error(f"[POST-MEETING] Fallback action items extraction failed: {ai_err}")
                aggregated["mom"] = "**Action Items:**\n- No specific action items were identified in the meeting."

        # ------------------------
        # Helper: Format On-Track Topics as Markdown Table
        # ------------------------
        def format_on_track_topics_table(items: List[Dict[str, str]]) -> str:
            """Convert structured on-track topic items into a Markdown table."""
            if not items:
                return "| Topic | Related Sub-Module | Related Discovery Topic |\n| --- | --- | --- |\n| No on-track topics identified | - | - |"
            
            table = ["| Topic | Related Sub-Module | Related Discovery Topic |", "| --- | --- | --- |"]
            for item in items:
                topic = item.get("topic", "").replace("|", "\\|")
                sub = item.get("related_submodule", "").replace("|", "\\|")
                disc = item.get("related_discovery_topic", "").replace("|", "\\|")
                table.append(f"| {topic} | {sub} | {disc} |")
            return "\n".join(table)


        # 2) On-track topics
        logging.info("[POST-MEETING] Processing on-track topics prompt...")
        on_track_prompt = f"""
        You are an experienced Business Analyst assisting in a Post-Meeting Analysis.
        Your role is to identify **On-Track Topics** — items discussed during the meeting that clearly align with the **agreed scope, deliverables, or requirements** documented in the Discovery Plan and SOW.

        ### INSTRUCTIONS
        1. Carefully review the meeting transcript and map each relevant discussion to:
        - The related **sub-module** or section from the SOW (e.g., Recruitment, Payroll, Asset Management, etc.)
        - The relevant **topic or requirement area** from the Discovery Plan (e.g., Functional Requirement, Data Flow, Integration).
        2. Include a topic as **On-Track** only if:
        - It directly supports an existing scope item or sub-module.
        - It represents progress, validation, or confirmation of in-scope deliverables.
        - It aligns with agreed business objectives or signed-off user stories.
        3. For each On-Track item, extract:
        - `topic`: concise phrase (≤ 20 words) summarizing the discussion point.
        - `related_submodule`: sub-area from the SOW most related to it.
        - `related_discovery_topic`: Discovery Plan topic or section most related to it.
        4. Avoid generic statements, duplicate items, or administrative talk.

        ### OUTPUT FORMAT
        Return **STRICT JSON ONLY**:
        {{
        "items": [
            {{
            "topic": "short descriptive phrase",
            "related_submodule": "SOW sub-module name or 'Not Found'",
            "related_discovery_topic": "Discovery Plan topic or 'Not Found'"
            }}
        ]
        }}

        ### CONTEXT
        SOW (Scope of Work): {sow_block}
        Discovery Plan: {discovery_block}
        Meeting Transcript: {transcript_block}
        """

        try:
            on_out = await call_llm_json(on_track_prompt)
            parsed_items = []

            if isinstance(on_out, dict):
                parsed_items = on_out.get("items", [])
            elif isinstance(on_out, str):
                try:
                    parsed_items = json.loads(on_out).get("items", [])
                except Exception:
                    parts = [p.strip("- •\t ") for p in on_out.replace("\n", ",").split(",")]
                    parsed_items = [{"topic": p, "related_submodule": "-", "related_discovery_topic": "-"} for p in parts if p]

            if isinstance(parsed_items, list):
                aggregated["on_track_topics"] = parsed_items
                aggregated["on_track_topics_table"] = format_on_track_topics_table(parsed_items)
            else:
                aggregated["on_track_topics"] = []
                aggregated["on_track_topics_table"] = format_on_track_topics_table([])

            logging.info(f"[POST-MEETING] On-track topics: {len(aggregated['on_track_topics'])} items")
        except Exception as e:
            logging.error(f"[POST-MEETING] On-track topics prompt failed: {e}")
            aggregated["on_track_topics"] = []
            aggregated["on_track_topics_table"] = format_on_track_topics_table([])

        def format_off_track_topics_table(items: List[Dict[str, str]]) -> str:
            """Convert structured off-track topic items into a detailed Markdown table."""
            if not items:
                return (
                    "| Status | Topic | Related to SOW | Related to Discovery |\n"
                    "| --- | --- | --- | --- |\n"
                    "| ✅ | No off-track topics identified | - | - |"
                )

            table = [
                "| Status | Topic | Related to SOW | Related to Discovery |",
                "| --- | --- | --- | --- |"
            ]
            
            for item in items:
                # Safely get values with defaults
                topic = str(item.get("topic", "")).replace("|", "\\|")
                sub = str(item.get("related_submodule", "Not in SOW")).replace("|", "\\|")
                disc = str(item.get("related_discovery_topic", "Not in Discovery")).replace("|", "\\|")
                
                # Determine status emoji
                status = "⚠️"  # Default warning
                if "not in" in sub.lower() or "not in" in disc.lower():
                    status = "❌"  # Critical if not in either document
                
                table.append(
                    f"| {status} | {topic} | {sub} | {disc} |"
                )
                
            return "\n".join(table)

        # -------------------
        # 3) Off-track topics
        # -------------------
        logging.info("[POST-MEETING] Processing off-track topics prompt...")

        off_track_prompt = """
        You are a Senior Business Analyst reviewing a meeting transcript against the Discovery Plan and SOW.

        ## TASK
        Identify **2-3 Off-Track Topics** — discussions, requests, or ideas that appear **outside the defined project scope** or **not covered** in the official requirement documentation.
        
        ### IMPORTANT INSTRUCTIONS:
        1. **MUST INCLUDE 2-3 TOPICS** - Always find and return between 2-3 off-track topics. If you can't find 2-3, look harder as there are always at least 2-3 potential off-track items in any meeting.
        2. **BE THOROUGH** - Carefully analyze every part of the discussion for potential scope creep or out-of-scope items.
        3. **BE SPECIFIC** - Each topic should be distinct and represent a separate concern or request.

        ### IDENTIFICATION CRITERIA:
        A topic is **Off-Track** if it meets ANY of these conditions:
        - Introduces new features, systems, or functionality not in current plans
        - Pertains to business areas not covered by the SOW
        - Expands scope, adds new integrations, or shifts priorities
        - Implies dependencies requiring formal change requests
        - Goes beyond current phase goals or high-level definitions

        ### OUTPUT REQUIREMENTS:
        For EACH of the 2-3 identified topics, provide:
        1. `topic`: Clear, specific phrase (15-25 words)
        2. `related_submodule`: Closest SOW section or "Not Found"
        3. `related_discovery_topic`: Closest Discovery Plan item or "Not Found"

        ### OUTPUT FORMAT (STRICT JSON ONLY):
        {{
          "items": [
            {{
                "topic": "short descriptive phrase summarizing the off-track point",
                "related_submodule": "SOW sub-module name or 'Not Found'",
                "related_discovery_topic": "Discovery Plan topic or 'Not Found'"
            }}
          ]
        }}

        ### EXAMPLES OF OFF-TRACK TOPICS:
        
        **Example 1:**
        ```json
        {
          "topic": "AI to perform prescriptive root cause analysis on win/loss reasons (beyond scoring).",
          "related_submodule": "Reports & Dashboards",
          "related_discovery_topic": "Sales Cloud + Einstein (Part 2)"
        }
        ```

        **Example 2:**
        ```json
        {
          "topic": "AI searching general web/search engines for potential leads or vendors.",
          "related_submodule": "Opportunity Identification",
          "related_discovery_topic": "Sales Cloud + Einstein (Part 1)"
        }
        ```

        **Example 3:**
        ```json
        {
          "topic": "Automated email campaign personalization based on social media activity.",
          "related_submodule": "Not Found",
          "related_discovery_topic": "Not Found"
        }
        ```

        ### FINAL OUTPUT REQUIREMENTS:
        1. **MUST** return EXACTLY 2-3 off-track topics
        2. **MUST** use the exact JSON structure shown in examples
        3. **MUST** include all three fields for each topic
        4. **MUST** return valid JSON that can be parsed
        ```

        ### CONTEXT
        SOW (Scope of Work): {sow_block}
        Discovery Plan: {discovery_block}
        Meeting Transcript: {transcript_block}
        """

        try:
            off_out = await call_llm_json(off_track_prompt)
            parsed_items = []

            if isinstance(off_out, dict):
                parsed_items = off_out.get("items", [])
            elif isinstance(off_out, str):
                try:
                    parsed_items = json.loads(off_out).get("items", [])
                except Exception:
                    parts = [p.strip("- •\t ") for p in off_out.replace("\n", ",").split(",")]
                    parsed_items = [{"topic": p, "related_submodule": "-", "related_discovery_topic": "-"} for p in parts if p]

            if isinstance(parsed_items, list):
                # Filter out any empty or invalid items
                valid_items = [
                    item for item in parsed_items 
                    if isinstance(item, dict) and 
                    item.get('topic', '').strip() and 
                    any(key in item for key in ['related_submodule', 'related_discovery_topic', 'impact', 'recommendation'])
                ]
                
                # Log the number of valid off-track topics found
                if valid_items:
                    logging.info(f"[POST-MEETING] Found {len(valid_items)} valid off-track topics")
                    for i, item in enumerate(valid_items, 1):
                        logging.info(f"[POST-MEETING] Off-track topic {i}: {item.get('topic', 'No topic')}")
                else:
                    logging.info("[POST-MEETING] No valid off-track topics identified")
                
                aggregated["off_track_topics"] = valid_items
                aggregated["off_track_topics_table"] = format_off_track_topics_table(valid_items)
            else:
                logging.warning("[POST-MEETING] Parsed items is not a list")
                aggregated["off_track_topics"] = []
                aggregated["off_track_topics_table"] = format_off_track_topics_table([])

            logging.info(f"[POST-MEETING] Off-track topics: {len(aggregated['off_track_topics'])} items")
        except Exception as e:
            logging.error(f"[POST-MEETING] Off-track topics prompt failed: {e}")
            aggregated["off_track_topics"] = []
            aggregated["off_track_topics_table"] = format_off_track_topics_table([])


        # 4) Open topics
        logging.info("[POST-MEETING] Processing open topics prompt...")
        open_prompt = f"""
        You are acting as a Business Analyst capturing **Open-Ended Topics** from a client meeting.

        These represent **questions, dependencies, or unclear items** that require **follow-up, clarification, or decision-making** after the meeting.

        ### INSTRUCTIONS
        1. Carefully analyze the transcript for:
        - Areas where the client or team was uncertain.
        - Points deferred for future discussion.
        - Requirements or dependencies that lack clarity or ownership.
        - Assumptions made without confirmation.
        2. Convert such items into **crisp, BA-style follow-up questions** or statements.
        3. Exclude casual or irrelevant queries (e.g., greetings, logistics).
        4. Prioritize **3–12 most important** follow-ups. Keep each ≤ 20 words.
        5. Ensure the topics are specific and actionable (avoid generic “to be discussed” phrases).

        ### OUTPUT FORMAT
        Return **STRICT JSON ONLY**, no markdown or prose:
        {{
        "items": [
            "Question or clarification 1",
            "Question or clarification 2"
        ]
        }}

        ### CONTEXT
        SOW (Scope of Work): {sow_block}
        Discovery Plan: {discovery_block}
        Meeting Transcript: {transcript_block}
        """
        try:
            open_out = await call_llm_json(open_prompt)
            if isinstance(open_out, dict):
                aggregated["open_topics"] = [str(x) for x in open_out.get("items", [])]
            elif isinstance(open_out, str):
                parts = [p.strip("- •\t ") for p in open_out.replace("\n", ",").split(",")]
                aggregated["open_topics"] = [p for p in parts if p]
            logging.info(f"[POST-MEETING] Open topics: {len(aggregated['open_topics'])} items")
        except Exception as e:
            logging.error(f"[POST-MEETING] Open topics prompt failed: {e}")
            aggregated["open_topics"] = []


        # 5) Provisional user stories
        logging.info("[POST-MEETING] Processing provisional user stories prompt...")
        stories_prompt = (
            "You are an expert Business Analyst (BA) AI assistant.\n"
            "Your task is to extract all *Provisional User Stories* from the meeting transcript below.\n"
            "These are new or changed requirements that were mentioned in the conversation.\n\n"
            "### INSTRUCTIONS\n"
            "- Only include requirements that are explicitly discussed or implied in the transcript.\n"
            "- Write each user story in clear, concise BA format (e.g., 'The system shall...', 'As a Manager, I want...').\n"
            "- Each story must have a probable 'module' or feature name, inferred from context (e.g., Payroll, HR, Analytics, Dashboard, Attendance, etc.).\n"
            "- Each story must include the following fixed fields:\n"
            "  * text → the full requirement/user story\n"
            "  * module → relevant functional area or subsystem\n"
            "  * status → always 'Provisional'\n"
            "  * scope_status → always 'Pending'\n"
            "  * scope_justification → short blank string (to be filled by scope analyzer later)\n\n"
            "### OUTPUT FORMAT\n"
            "Return STRICT JSON ONLY — no markdown, no prose — in this exact schema:\n"
            "{\n"
            "  \"stories\": [\n"
            "    {\n"
            "      \"text\": \"The system shall ...\",\n"
            "      \"module\": \"Payroll Management\",\n"
            "      \"status\": \"Provisional\",\n"
            "      \"scope_status\": \"Pending\",\n"
            "      \"scope_justification\": \"\"\n"
            "    }\n"
            "  ]\n"
            "}\n\n"
            "If there are no new or updated requirements, return:\n"
            "{\"stories\": []}\n\n"
            "### CONTEXT\n"
            f"SOW (Scope of Work): {sow_block}\n"
            f"Discovery Plan: {discovery_block}\n"
            f"Speaker Tags: {speaker_tags_block}\n"
            f"Transcript: {transcript_block}\n"
        )
        try:
            stories_out = await call_llm_json(stories_prompt)
            if isinstance(stories_out, dict):
                stories = stories_out.get("stories", [])
                normalized: List[Dict[str, Any]] = []
                for item in stories:
                    if isinstance(item, dict):
                        normalized.append({
                            "text": str(item.get("text", "")),
                            "module": str(item.get("module", "General")),
                            "status": str(item.get("status", "Provisional")),
                            "scope_status": str(item.get("scope_status", "Pending")),
                            "scope_justification": str(item.get("scope_justification", "")),
                        })
                    else:
                        normalized.append({
                            "text": str(item),
                            "module": "General",
                            "status": "Provisional",
                            "scope_status": "Pending",
                            "scope_justification": ""
                        })
                aggregated["provisional_user_stories"] = normalized
            elif isinstance(stories_out, str):
                # Attempt to parse JSON after cleaning fences
                cleaned = stories_out
                if cleaned.startswith("```"):
                    cleaned = cleaned.split("\n", 1)[-1]
                if cleaned.endswith("```"):
                    cleaned = cleaned.rsplit("\n", 1)[0]
                cleaned = cleaned.strip()
                added: List[Dict[str, Any]] = []
                try:
                    obj = json.loads(cleaned)
                    arr = obj.get("stories", []) if isinstance(obj, dict) else obj
                    for item in arr:
                        if isinstance(item, dict):
                            added.append({
                                "text": str(item.get("text", "")),
                                "module": str(item.get("module", "General")),
                                "status": str(item.get("status", "Provisional")),
                                "scope_status": str(item.get("scope_status", "Pending")),
                                "scope_justification": str(item.get("scope_justification", "")),
                            })
                        else:
                            added.append({
                                "text": str(item),
                                "module": "General",
                                "status": "Provisional",
                                "scope_status": "Pending",
                                "scope_justification": ""
                            })
                except Exception:
                    # Fallback: split lines into simple story texts
                    for line in cleaned.splitlines():
                        val = line.strip("- •\t ")
                        if not val:
                            continue
                        added.append({
                            "text": val,
                            "module": "General",
                            "status": "Provisional",
                            "scope_status": "Pending",
                            "scope_justification": ""
                        })
                if added:
                    aggregated["provisional_user_stories"] = added
            logging.info(f"[POST-MEETING] Provisional stories: {len(aggregated['provisional_user_stories'])} items")
        except Exception as e:
            logging.error(f"[POST-MEETING] Provisional stories prompt failed: {e}")
            aggregated["provisional_user_stories"] = []

    # Ensure all fields have data - deterministic, honest fallbacks
    if not aggregated["mom"]:
        # Keep fallback concise and do not include transcript snippet
        aggregated["mom"] = (
            "### Minutes of Meeting\n"
            "- AI backend unavailable or failed to generate summary.\n"
            "- Please configure GOOGLE_API_KEY and retry."
        )
    
    # Do not fabricate topics when AI is unavailable; keep lists empty
    if not aggregated["on_track_topics"]:
        aggregated["on_track_topics"] = []
    
    if not aggregated["off_track_topics"]:
        aggregated["off_track_topics"] = []
    
    if not aggregated["open_topics"]:
        # In fallback mode, do not fabricate or derive open topics
        aggregated["open_topics"] = []
    
    if not aggregated["provisional_user_stories"]:
        aggregated["provisional_user_stories"] = []

    logging.info(f"[POST-MEETING] Final result: mom={len(aggregated['mom'])} chars, on_track={len(aggregated['on_track_topics'])}, off_track={len(aggregated['off_track_topics'])}, open={len(aggregated['open_topics'])}, stories={len(aggregated['provisional_user_stories'])}")
    return aggregated