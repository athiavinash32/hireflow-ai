import streamlit as st
from pathlib import Path
import sys
import os
import importlib
import tempfile
import json
from typing import Dict, Any, List

# -------------------------------------------------
# Add project root to path
# -------------------------------------------------
project_root = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(project_root))

# reload during dev
# import core.parser
# importlib.reload(core.parser)

# -------------------------------------------------
# Core imports
# -------------------------------------------------
from core.ingestion import DocumentProcessor
from core.parser import ResumeParser
from core.vector_store import VectorStore
from core.generation import RetrievalAnswerGenerator

from pipeline import (
    process_resume_file,
    upsert_single_resume,
    search_and_summarize_resumes,
)

# -------------------------------------------------
# Page config
# -------------------------------------------------
st.set_page_config(
    page_title="HireFlow",
    page_icon="🎯",
    layout="wide",
)


# -------------------------------------------------
# System Manager (UNCHANGED concept, extended)
# -------------------------------------------------
class SystemManager:
    def __init__(self):
        self._components = {}
        self._initialized = False

    def initialize(self) -> bool:
        if self._initialized:
            return True

        try:
            self._components = {
                "document_processor": DocumentProcessor(),
                "resume_parser": ResumeParser(),
                "vector_store": VectorStore(),
                "answer_generator": RetrievalAnswerGenerator(),
            }

            self._components["vector_store"].initialize()
            self._initialized = True
            return True

        except Exception as e:
            st.error(f"System initialization failed: {e}")
            return False

    def get(self, name: str):
        if not self._initialized:
            raise RuntimeError("System not initialized")
        return self._components.get(name)


# -------------------------------------------------
# HireFlow UI
# -------------------------------------------------
class HireFlow:
    def __init__(self, system_manager: SystemManager):
        self.sm = system_manager

    # ---------------- Sidebar ----------------
    def render_sidebar(self):
        st.sidebar.title("🎯 HireFlow")
        page = st.sidebar.radio(
            "Navigate",
            ["📄 Upload Resumes", "🔍 Search Candidates"],
        )
        st.sidebar.markdown("---")
        st.sidebar.caption("AI Resume Search Engine")
        return page

    # ---------------- Upload Page ----------------
    def render_upload_page(self):
        st.header("📄 Upload & Index Resumes")
        st.info("Upload PDF resumes to parse and index into the system.")

        files = st.file_uploader(
            "Select PDF resumes",
            type="pdf",
            accept_multiple_files=True,
        )

        if files and st.button("🚀 Process & Index", type="primary"):
            dp = self.sm.get("document_processor")
            rp = self.sm.get("resume_parser")
            vs = self.sm.get("vector_store")

            with st.spinner("Processing resumes..."):
                for file in files:
                    try:
                        with tempfile.NamedTemporaryFile(
                            delete=False, suffix=".pdf"
                        ) as tmp:
                            tmp.write(file.getbuffer())
                            tmp_path = Path(tmp.name)

                        parsed = process_resume_file(dp, rp, tmp_path)

                        if parsed:
                            upsert_single_resume(
                                vs, parsed, tmp_path, original_filename=file.name
                            )
                            st.success(f"✅ Indexed: {file.name}")
                        else:
                            st.warning(f"⚠️ Skipped: {file.name}")

                    except Exception as e:
                        st.error(f"❌ {file.name}: {e}")

                    finally:
                        if tmp_path and tmp_path.exists():
                            try:
                                os.remove(tmp_path)
                            except Exception as e:
                                st.warning(
                                    f"⚠️ Could not delete temp file {tmp_path.name}: {e}"
                                )

            st.success("🎉 Resume ingestion completed")

    # ---------------- Job Description ----------------
    def _build_jd_from_ui(self) -> Dict[str, Any]:
        st.subheader("📝 Enter Job Requirements")

        role = st.text_input("Role *", placeholder="Senior DevOps Engineer")

        experience_required = st.number_input(
            "Minimum Experience (years) *", min_value=0, max_value=40, value=3, step=1
        )

        skills = st.multiselect(
            "Required Skills *",
            [
                "Python",
                "Bash",
                "AWS",
                "Azure",
                "Docker",
                "Kubernetes",
                "Terraform",
                "Jenkins",
                "GitHub Actions",
                "React",
                "Next.js",
                "Node.js",
                "MongoDB",
                "PostgreSQL",
            ],
        )

        col1, col2 = st.columns(2)
        with col1:
            title = st.text_input("Job Title", placeholder="Senior DevOps Engineer")
            location = st.text_input(
                "Location", placeholder="India / Bengaluru / Remote"
            )
        with col2:
            employment_type = st.selectbox(
                "Employment Type", ["Full-time", "Contract", "Internship"]
            )

        responsibilities = st.text_area(
            "Responsibilities (one per line)",
            placeholder="Design AWS infrastructure\nManage Kubernetes clusters\nBuild CI/CD pipelines",
            height=120,
        )

        description = st.text_area(
            "Job Description (free text)",
            placeholder="Looking for an experienced DevOps engineer...",
            height=150,
        )

        # Mandatory
        if not role:
            st.error("❌ Role is mandatory")
            st.stop()

        if experience_required is None:
            st.error("❌ Experience is mandatory")
            st.stop()

        if not skills:
            st.error("❌ At least one skill is required")
            st.stop()

        # Build JD dict (EXACT KEYS)
        jd_dict: Dict[str, Any] = {
            "job_id": "jd_ui_generated",
            "title": title.strip() or role.strip(),
            "role": role.strip(),
            "location": location.strip(),
            "experience_required": int(experience_required),
            "employment_type": employment_type,
            "skills": skills,
            "responsibilities": [
                r.strip() for r in responsibilities.split("\n") if r.strip()
            ],
            "text": description.strip(),
        }

        return jd_dict

    # ---------------- Search Page ----------------

    # JD - User Selection
    def render_search_page(self):
        st.header("🔍 Search Candidates")

        jd_dict = self._build_jd_from_ui()

        with st.expander("📋 Job Description Preview"):
            st.json(jd_dict)

        if st.button("🚀 Search Candidates", type="primary"):
            vs = self.sm.get("vector_store")
            ag = self.sm.get("answer_generator")

            with st.spinner("Searching candidates..."):
                llm_output = search_and_summarize_resumes(vs, ag, jd_dict)
                st.session_state["llm_output"] = llm_output

        # Render results
        output = st.session_state.get("llm_output")

        if not output:
            return

        if not output.get("success"):
            st.error(output.get("error", "Unknown error"))
            return

        st.subheader("🏆 Ranked Candidates")

        for c in output.get("candidates", []):
            with st.expander(
                f"#{c['rank']} • {c['name']} "
                f"(Score: {c['match_score']}), ID: {c['candidate_id']}",
            ):
                st.markdown("**Summary**")
                st.write(c.get("summary", ""))

                col1, col2 = st.columns(2)
                with col1:
                    st.markdown("**Strengths**")
                    for s in c.get("strengths", []):
                        st.write(f"✅ {s}")
                with col2:
                    st.markdown("**Gaps**")
                    if c.get("gaps"):
                        for g in c["gaps"]:
                            st.write(f"⚠️ {g}")
                    else:
                        st.write("No major gaps")

                st.markdown("**Recommendation**")
                st.info(c.get("recommendation", "NA"))


    # JD - Upload JSON
    def render_search_page_jd_json(self):
        st.header("🔍 Search Candidates")

        st.info("Upload a Job Description JSON to find best matching candidates.")
        jd_file = st.file_uploader("Upload JD (.json)", type="json")

        if jd_file:
            jd_dict = json.load(jd_file)
            st.subheader("📋 Job Description Preview")
            st.json(jd_dict)

            if st.button("🔎 Search", type="primary"):
                vs = self.sm.get("vector_store")
                ag = self.sm.get("answer_generator")

                with st.spinner("Searching candidates..."):
                    llm_output = search_and_summarize_resumes(vs, ag, jd_dict)
                    st.session_state["llm_output"] = llm_output

            # ---------- Render Results / Errors ----------
            output = st.session_state.get("llm_output")

            if not output:
                return

            if not output.get("success"):
                st.error(output.get("error", "Unknown error occurred."))
                return

            candidates = output.get("candidates", [])

            if not candidates:
                st.warning("No matching candidates found.")
                return

            st.markdown("---")
            st.subheader("🏆 Ranked Candidates")
            st.caption(f"Job ID: **{output.get('job_id', 'NA')}**")

            for c in candidates:
                with st.expander(
                    f"#{c['rank']} • {c['name']} "
                    f"(Score: {c['match_score']}), ID: {c['candidate_id']}",
                    expanded=False,
                ):
                    col1, col2 = st.columns(2)

                    with col1:
                        st.markdown("**Strengths**")
                        for s in c.get("strengths", []):
                            st.write(f"✅ {s}")

                    with col2:
                        st.markdown("**Gaps**")
                        if c.get("gaps"):
                            for g in c["gaps"]:
                                st.write(f"⚠️ {g}")
                        else:
                            st.write("No major gaps")

                    st.markdown("**Recommendation**")
                    st.info(c.get("recommendation", "NA"))

                    st.markdown("**Summary**")
                    st.write(c.get("summary", ""))


# -------------------------------------------------
# Session-safe initializer
# -------------------------------------------------
def get_or_create_system_manager():
    if "system_manager" not in st.session_state:
        sm = SystemManager()
        if sm.initialize():
            st.session_state["system_manager"] = sm
        else:
            st.stop()
    return st.session_state["system_manager"]


# -------------------------------------------------
# Main
# -------------------------------------------------
def main():
    st.title("🎯 HireFlow – AI Resume Search")

    system_manager = get_or_create_system_manager()
    ui = HireFlow(system_manager)

    page = ui.render_sidebar()

    if page == "📄 Upload Resumes":
        ui.render_upload_page()
    else:
        # ui.render_search_page_jd_json()
        ui.render_search_page()


if __name__ == "__main__":
    main()
