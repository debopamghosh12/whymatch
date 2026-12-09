"""Label eval data locally: streamlit run evals/label_app.py

Jobs page: a profile and one job (title, company, location, level, trimmed description);
press 0 / 1 / 2 (not relevant / okay / great fit), S to skip, U to undo. Saves every
keypress to evals/labels.jsonl, so you can stop any time and resume where you left off.
No model scores or search ranks are shown, and jobs come in a fixed shuffled order.

Reasons page: the reason sample from evals/run.py (evals/reasons_to_label.jsonl); press
Y / P / N for "the quote supports the claim" and 1 / 0 for "relevant to the profile".
Saves to evals/reason_labels.jsonl.
"""

from __future__ import annotations

import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))

import streamlit as st  # noqa: E402

from evals.common import (  # noqa: E402
    LABELS, POOL, REASON_LABELS, REASONS_TO_LABEL, add_label, add_reason_label, current_labels,
    current_reason_labels, labelled_count, labelling_queue, load_profiles, next_item, read_jsonl, undo_last,
)

GRADES = {0: "0 · Not relevant", 1: "1 · Okay", 2: "2 · Great fit"}
RUBRIC = """Judge each job **only** against the profile on the left, as if it were a real person.

**2 = Great fit.** I'd tell this person to apply today. Right role type, level within reach
(their years or at most +1), location works, and several of their skills are asked for.

**1 = Okay.** Worth a look, but something's off: one level up, partial skill overlap,
adjacent role (e.g. data engineer for a backend profile), or location is a stretch.

**0 = Not relevant.** Wrong function, clearly too senior (3+ years above), location
impossible, or hits a dealbreaker.

**Rules**
- Don't reward a job just because it's a famous company.
- Unknown seniority: judge from the description's years/requirements.
- If unsure between two grades, pick the lower one.
- Skip (S) only if the description is broken or empty.
"""
SCOPES = {"dev-first": "Dev first, then test (recommended)", "dev": "Dev only", "test": "Test only"}


def profile_card(profile) -> None:
    st.markdown("**Profile**")
    st.text(profile.describe())


def jobs_page() -> None:
    profiles = load_profiles()
    by_id = {p.id: p for p in profiles}
    pool = read_jsonl(POOL)
    if not pool:
        st.error("No label pool yet. Run: python -m evals.build_pool")
        return
    scope = st.sidebar.radio("What to label", list(SCOPES), format_func=SCOPES.get, key="scope")
    with st.sidebar.expander("How to grade", expanded=True):
        st.markdown(RUBRIC)
    items = labelling_queue(pool, profiles, scope)
    labels = current_labels(LABELS)
    done = labelled_count(items, labels)
    st.progress(done / len(items) if items else 1.0, text=f"{done} / {len(items)} labelled")
    for split in ("dev", "test"):
        part = [it for it in items if by_id[it["profile_id"]].split == split]
        if part:
            st.sidebar.write(f"{split}: {labelled_count(part, labels)} / {len(part)}")

    item = next_item(items, labels)
    undo = st.button("↶ Undo (U)", shortcut="U", key="undo")
    if undo:
        last = undo_last(LABELS)
        st.toast(f"Undid {last['profile_id']} / job {last['job_id']}" if last else "Nothing to undo")
        st.rerun()
    if item is None:
        st.success("All done for this scope. Thank you!")
        return

    ep = by_id[item["profile_id"]]
    key = (item["profile_id"], int(item["job_id"]))
    left, right = st.columns([2, 3])
    with left:
        st.caption(f"Profile {ep.id} ({ep.split})"
                   + (" · you skipped this job before" if key in labels and labels[key] is None else ""))
        profile_card(ep.profile)
    with right:
        st.subheader(item["title"])
        st.write(f"**{item['company']}** · {item['location']} · level: {item['level']}")
        st.text_area("Description", item["description"], height=420, disabled=True, label_visibility="collapsed")
        if item.get("url"):
            st.caption(f"[Open the posting]({item['url']})")

    cols = st.columns(4)
    for col, (grade, text) in zip(cols, GRADES.items()):
        if col.button(text, shortcut=str(grade), key=f"g{grade}", use_container_width=True,
                      type="primary" if grade == 2 else "secondary"):
            add_label(ep.id, item["job_id"], grade, LABELS)
            st.rerun()
    if cols[3].button("Skip (S)", shortcut="S", key="skip", use_container_width=True):
        add_label(ep.id, item["job_id"], None, LABELS)
        st.rerun()
    st.caption("2 = apply today · 1 = worth a look, something's off · 0 = not relevant. "
               "Unsure between two? Pick the lower. Full rubric in the sidebar.")


def reasons_page() -> None:
    items = read_jsonl(REASONS_TO_LABEL)
    if not items:
        st.info("No reason sample yet. Run python -m evals.run once (online) to create evals/reasons_to_label.jsonl.")
        return
    profiles = {p.id: p for p in load_profiles()}
    mine = current_reason_labels(REASON_LABELS)
    done = sum(it["reason_id"] in mine for it in items)
    st.progress(done / len(items), text=f"{done} / {len(items)} reasons labelled")
    todo = [it for it in items if it["reason_id"] not in mine]
    if st.button("↶ Undo (U)", shortcut="U", key="r_undo"):
        undo_last(REASON_LABELS)
        st.session_state.pop("supports", None)
        st.rerun()
    if not todo:
        st.success("All reasons labelled.")
        return
    it = todo[0]
    profile_card(profiles[it["profile_id"]].profile)
    st.subheader(f"{it['title']} · {it['company']}")
    st.markdown(f"**Claim:** {it['claim']}")
    st.markdown(f"**Quote:** “{it['quote']}”")
    if it.get("profile_match"):
        st.caption(f"Profile item it cites: {it['profile_match']}")
    with st.expander("Job text around the quote", expanded=True):
        st.text(it["context"])

    st.write("**Does the quote support the claim?**")
    c = st.columns(3)
    for col, (val, key) in zip(c, (("yes", "Y"), ("partial", "P"), ("no", "N"))):
        chosen = st.session_state.get("supports") == val
        if col.button(f"{val} ({key})", shortcut=key, key=f"s_{val}", type="primary" if chosen else "secondary",
                      use_container_width=True):
            st.session_state["supports"] = val
            st.rerun()
    st.write("**Is it relevant to this person's profile?** (pick support first)")
    c = st.columns(2)
    for col, (val, key) in zip(c, (("yes", "1"), ("no", "0"))):
        if col.button(f"{val} ({key})", shortcut=key, key=f"rel_{val}", use_container_width=True,
                      disabled="supports" not in st.session_state):
            add_reason_label(it["reason_id"], st.session_state.pop("supports"), val, REASON_LABELS)
            st.rerun()


def main() -> None:
    st.set_page_config(page_title="WhyMatch labels", layout="wide")
    page = st.sidebar.radio("Label", ("Jobs", "Reasons"), key="page")
    jobs_page() if page == "Jobs" else reasons_page()


main()
