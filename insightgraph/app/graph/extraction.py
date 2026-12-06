"""Entity and relationship extraction from Redwood Inference documents."""

from __future__ import annotations

import hashlib
import re
from typing import Any, Dict, List, Optional, Set, Tuple

from app.models import DocumentRecord, EntityRecord, RelationshipRecord


_EMAIL_RE = re.compile(r"^(.*?)\s*<([^<>@\s]+@[^<>@\s]+)>$")
_ROLE_SUFFIX_RE = re.compile(r"\s*\([^)]{1,40}\)\s*$")
_TICKET_RE = re.compile(r"\b((?:ENG|DES|SUP|INT|PM|RED|PROD|OPS|SEC|INFRA|DOCS|HB|CRM)-\d+)\b")
_PR_REF_RE = re.compile(r"(?:pull/|PR\s*#?|pr-)(\d{3,6})\b")
_NON_ALNUM_RE = re.compile(r"[^a-z0-9@._-]+")


def normalize_entity_name(raw_name: str) -> str:
    """Normalize display name by stripping email wrappers, role tags, and extra whitespace."""
    name = str(raw_name or "").strip()
    m = _EMAIL_RE.match(name)
    if m:
        name = m.group(1).strip() or m.group(2).strip()
    name = _ROLE_SUFFIX_RE.sub("", name).strip()
    name = re.sub(r"\s+", " ", name)
    return name


def canonical_slug(text: str) -> str:
    """Create deterministic slug for entity IDs."""
    norm = normalize_entity_name(text).lower().replace(" ", "_")
    slug = _NON_ALNUM_RE.sub("_", norm).strip("_")
    return slug[:80] if slug else hashlib.sha1(text.encode("utf-8")).hexdigest()[:12]


def make_entity_id(entity_type: str, key: str) -> str:
    """Generate stable, type-scoped entity ID."""
    etype = entity_type.lower().replace(" ", "_")
    return f"{etype}::{canonical_slug(key)}"


def make_rel_id(source_id: str, rel_type: str, target_id: str, provenance: str) -> str:
    """Generate deterministic relationship ID."""
    raw = f"{source_id}|{rel_type}|{target_id}|{provenance}"
    digest = hashlib.sha1(raw.encode("utf-8")).hexdigest()[:16]
    return f"rel::{digest}"


def parse_person_identity(
    raw_person: str,
    source_system: str,
    employee_lookup: Dict[str, Dict[str, Any]],
) -> Tuple[str, str, Dict[str, Any]]:
    """
    Resolve person name and identity scope carefully to avoid erroneous merging.

    - External emails include email domain in the canonical key.
    - Single-token Slack handles are scoped to slack unless matched unambiguously
      to a unique full name in the employee directory.
    """
    raw = str(raw_person or "").strip()
    attrs: Dict[str, Any] = {}
    email_match = _EMAIL_RE.match(raw)
    email = ""
    if email_match:
        display = normalize_entity_name(email_match.group(1))
        email = email_match.group(2).strip().lower()
        attrs["email"] = email
        if not display:
            display = email.split("@")[0].replace(".", " ").title()
    else:
        display = normalize_entity_name(raw)

    if not display or display.lower() in {"unknown", "none", "n/a", "bot"}:
        return "", "", {}

    # Ignore bot handles
    if display.lower().endswith("-bot") or display.lower().endswith("bot"):
        return "", "", {}

    norm_lower = display.lower()

    # Check exact match in Redwood employee directory
    if norm_lower in employee_lookup:
        emp = employee_lookup[norm_lower]
        emp_email = str(emp.get("email", "")).lower()
        if email and emp_email and email != emp_email:
            # Different email domain/address despite same name -> do NOT merge!
            domain = email.split("@")[-1]
            return make_entity_id("Person", f"{display}__{domain}"), display, attrs
        attrs.update(
            {
                "department": emp.get("department", ""),
                "title": emp.get("title", ""),
                "email": emp.get("email", ""),
                "affiliation": "Redwood Inference",
            }
        )
        return make_entity_id("Person", display), display, attrs

    # External email -> scope by domain so homonyms at different orgs stay distinct
    if email:
        domain = email.split("@")[-1]
        if domain != "redwoodinference.com":
            attrs["email_domain"] = domain
            return make_entity_id("Person", f"{display}__{domain}"), display, attrs
        return make_entity_id("Person", display), display, attrs

    # Single-word handle (common in Slack): only merge with directory if unique first name
    if " " not in display and source_system == "slack":
        first_matches = [
            (k, v) for k, v in employee_lookup.items() if k.split(" ")[0] == norm_lower
        ]
        if len(first_matches) == 1:
            full_key, emp = first_matches[0]
            canonical_name = emp.get("name", display)
            attrs.update(
                {
                    "department": emp.get("department", ""),
                    "title": emp.get("title", ""),
                    "email": emp.get("email", ""),
                    "affiliation": "Redwood Inference",
                    "matched_handle": display,
                }
            )
            return make_entity_id("Person", canonical_name), canonical_name, attrs
        # Ambiguous or unknown handle -> keep scoped so we don't merge unrelated people
        attrs["handle_scope"] = "slack"
        return make_entity_id("Person", f"{display}__slack"), display, attrs

    return make_entity_id("Person", display), display, attrs


def build_employee_lookup(departments: Dict[str, List[Dict[str, Any]]]) -> Dict[str, Dict[str, Any]]:
    """Index employee_directory.yaml by lowercase full name."""
    lookup: Dict[str, Dict[str, Any]] = {}
    for dept, members in (departments or {}).items():
        if not isinstance(members, list):
            continue
        for member in members:
            name = str(member.get("name", "")).strip()
            if name:
                record = dict(member)
                record["department"] = dept
                lookup[name.lower()] = record
    return lookup


def extract_from_document(
    doc: DocumentRecord,
    employee_lookup: Dict[str, Dict[str, Any]],
) -> Tuple[List[EntityRecord], List[RelationshipRecord]]:
    """
    Extract entities and relationships from a normalized document.

    Uses structured metadata first (`provenance="structured_metadata"`), followed by
    deterministic text pattern matching (`provenance="pattern_extracted"`).
    """
    entities: Dict[str, EntityRecord] = {}
    relationships: Dict[str, RelationshipRecord] = {}

    def ensure_entity(
        entity_id: str,
        name: str,
        entity_type: str,
        provenance: str = "structured_metadata",
        attributes: Optional[Dict[str, Any]] = None,
    ) -> str:
        if entity_id not in entities:
            entities[entity_id] = EntityRecord(
                entity_id=entity_id,
                name=name,
                normalized_name=normalize_entity_name(name).lower(),
                entity_type=entity_type,
                provenance=provenance,
                source_doc_ids=[doc.doc_id],
                attributes=dict(attributes or {}),
            )
        else:
            if doc.doc_id not in entities[entity_id].source_doc_ids:
                entities[entity_id].source_doc_ids.append(doc.doc_id)
            if attributes:
                entities[entity_id].attributes.update(attributes)
        return entity_id

    def add_rel(
        src_id: str,
        rel_type: str,
        tgt_id: str,
        provenance: str = "structured_metadata",
        confidence: float = 1.0,
    ) -> None:
        if not src_id or not tgt_id or src_id == tgt_id:
            return
        rel_id = make_rel_id(src_id, rel_type, tgt_id, provenance)
        if rel_id not in relationships:
            relationships[rel_id] = RelationshipRecord(
                rel_id=rel_id,
                source_entity_id=src_id,
                target_entity_id=tgt_id,
                relationship_type=rel_type,
                provenance=provenance,
                confidence=confidence,
                source_doc_ids=[doc.doc_id],
            )

    meta = doc.metadata or {}

    # 1. Document node
    doc_node_id = ensure_entity(
        entity_id=f"document::{doc.doc_id}",
        name=doc.title,
        entity_type="Document",
        provenance="structured_metadata",
        attributes={
            "doc_id": doc.doc_id,
            "source_system": doc.source_system,
            "doc_type": doc.doc_type or doc.source_system,
            "created_at": doc.created_at or "",
        },
    )

    # 2. People & roles from structured fields
    person_role_fields: List[Tuple[str, str]] = [
        ("author", "CREATED_BY"),
        ("creator", "CREATED_BY"),
        ("owner", "OWNED_BY"),
        ("redwood_owner", "OWNED_BY"),
        ("mailbox_owner", "OWNED_BY"),
        ("account_owner", "OWNED_BY"),
        ("assignee", "ASSIGNED_TO"),
        ("se_assigned", "ASSIGNED_TO"),
        ("solutions_engineer", "ASSOCIATED_WITH"),
        ("customer_success_manager", "ASSOCIATED_WITH"),
        ("reporter", "REPORTED_BY"),
        ("reviewers", "REVIEWED_BY"),
        ("collaborators", "COLLABORATED_ON"),
        ("participants", "PARTICIPATES_IN"),
        ("participants_internal", "PARTICIPATES_IN"),
        ("participants_external", "PARTICIPATES_IN"),
        ("redwood_attendees", "PARTICIPATES_IN"),
        ("customer_attendees", "PARTICIPATES_IN"),
    ]

    doc_people_ids: List[str] = []
    for field, rel_type in person_role_fields:
        raw_val = meta.get(field)
        if not raw_val:
            continue
        values = raw_val if isinstance(raw_val, list) else [raw_val]
        for item in values:
            pid, pname, pattrs = parse_person_identity(str(item), doc.source_system, employee_lookup)
            if not pid:
                continue
            ensure_entity(pid, pname, "Person", "structured_metadata", pattrs)
            doc_people_ids.append(pid)
            if rel_type in {"CREATED_BY", "OWNED_BY", "ASSIGNED_TO", "REPORTED_BY", "REVIEWED_BY"}:
                add_rel(doc_node_id, rel_type, pid, "structured_metadata", 1.0)
            else:
                add_rel(pid, rel_type, doc_node_id, "structured_metadata", 1.0)

    # 3. Organizations / Customers / Competitors
    org_ids: List[str] = []
    for field in ("customer_company", "company_name", "related_account"):
        val = meta.get(field)
        if val and isinstance(val, str) and val.strip():
            cname = normalize_entity_name(val)
            cid = make_entity_id("Customer", cname)
            cattrs: Dict[str, Any] = {}
            if meta.get("company_id"):
                cattrs["company_id"] = str(meta["company_id"])
            if meta.get("industry"):
                cattrs["industry"] = str(meta["industry"])
            if meta.get("account_tier") or meta.get("customer_tier"):
                cattrs["tier"] = str(meta.get("account_tier") or meta.get("customer_tier"))
            ensure_entity(cid, cname, "Customer", "structured_metadata", cattrs)
            add_rel(doc_node_id, "ASSOCIATED_WITH", cid, "structured_metadata", 1.0)
            org_ids.append(cid)

    for field in ("competitors", "competitors_mentioned"):
        raw_val = meta.get(field)
        if not raw_val:
            continue
        vals = raw_val if isinstance(raw_val, list) else [raw_val]
        for comp in vals:
            cname = normalize_entity_name(str(comp))
            if cname:
                oid = make_entity_id("Organization", cname)
                ensure_entity(oid, cname, "Organization", "structured_metadata", {"role": "competitor"})
                add_rel(doc_node_id, "MENTIONS", oid, "structured_metadata", 1.0)

    # 4. Teams / Spaces / Channels
    team_ids: List[str] = []
    for field, etype in (
        ("owner_team", "Department"),
        ("team", "Department"),
        ("space", "Department"),
        ("channel", "Communication"),
    ):
        val = meta.get(field)
        if val and isinstance(val, str) and val.strip():
            tname = normalize_entity_name(val)
            tid = make_entity_id(etype, tname)
            ensure_entity(tid, tname, etype, "structured_metadata")
            add_rel(doc_node_id, "BELONGS_TO", tid, "structured_metadata", 1.0)
            team_ids.append(tid)

    # Connect internal people to team/department if both present
    for pid in doc_people_ids:
        p_ent = entities.get(pid)
        if p_ent and p_ent.attributes.get("affiliation") == "Redwood Inference":
            dept = p_ent.attributes.get("department")
            if dept:
                did = make_entity_id("Department", dept)
                ensure_entity(did, dept, "Department", "structured_metadata")
                add_rel(pid, "WORKS_FOR", did, "structured_metadata", 1.0)

    # 5. Projects / Tickets / PRs / Deals
    primary_issue_id: Optional[str] = None
    if meta.get("project") and isinstance(meta["project"], str):
        proj_name = normalize_entity_name(meta["project"])
        proj_id = make_entity_id("Project", proj_name)
        ensure_entity(proj_id, proj_name, "Project", "structured_metadata")
        add_rel(doc_node_id, "BELONGS_TO", proj_id, "structured_metadata", 1.0)

    if meta.get("key") and isinstance(meta["key"], str):
        key_name = meta["key"].strip().upper()
        issue_type = "Issue"
        primary_issue_id = make_entity_id(issue_type, key_name)
        ensure_entity(
            primary_issue_id,
            key_name,
            issue_type,
            "structured_metadata",
            {
                "status": str(meta.get("status", "")),
                "priority": str(meta.get("priority", "")),
                "severity": str(meta.get("severity", "")),
            },
        )
        add_rel(doc_node_id, "REPRESENTS", primary_issue_id, "structured_metadata", 1.0)
        for cid in org_ids:
            add_rel(primary_issue_id, "ASSOCIATED_WITH", cid, "structured_metadata", 1.0)

    if meta.get("pr_number"):
        pr_label = f"PR-{meta['pr_number']}"
        pr_id = make_entity_id("Project", pr_label)
        ensure_entity(pr_id, pr_label, "Project", "structured_metadata", {"repo": str(meta.get("repo", ""))})
        add_rel(doc_node_id, "REPRESENTS", pr_id, "structured_metadata", 1.0)

    if meta.get("crm_deal_id") and isinstance(meta["crm_deal_id"], str):
        deal_name = meta["crm_deal_id"].strip()
        deal_id = make_entity_id("Project", deal_name)
        ensure_entity(deal_id, deal_name, "Project", "structured_metadata", {"kind": "crm_deal"})
        add_rel(doc_node_id, "ASSOCIATED_WITH", deal_id, "structured_metadata", 1.0)
        for cid in org_ids:
            add_rel(deal_id, "ASSOCIATED_WITH", cid, "structured_metadata", 1.0)

    # Linked issues / dependencies / cross-system references
    link_fields: List[Tuple[str, str]] = [
        ("linked_issues", "RELATED_TO"),
        ("linked_linear", "RELATED_TO"),
        ("linked_jira", "RELATED_TO"),
        ("linked_support_tickets", "RELATED_TO"),
        ("dependencies", "DEPENDS_ON"),
        ("parent_issue", "PART_OF"),
    ]
    for field, rel_type in link_fields:
        raw_val = meta.get(field)
        if not raw_val:
            continue
        vals = raw_val if isinstance(raw_val, list) else [raw_val]
        for ref in vals:
            ref_str = str(ref).strip().upper()
            if not ref_str:
                continue
            ref_id = make_entity_id("Issue", ref_str)
            ensure_entity(ref_id, ref_str, "Issue", "structured_metadata")
            anchor = primary_issue_id or doc_node_id
            add_rel(anchor, rel_type, ref_id, "structured_metadata", 1.0)

    # 6. Products, Components, Affected Models, Topics/Labels
    for field, etype, rel_type in [
        ("interested_products", "Product", "ASSOCIATED_WITH"),
        ("components", "Product", "USES_COMPONENT"),
        ("affected_models", "Product", "IMPACTS"),
        ("labels", "Topic", "TAGGED_WITH"),
        ("tags", "Topic", "TAGGED_WITH"),
        ("topics", "Topic", "TAGGED_WITH"),
    ]:
        raw_val = meta.get(field)
        if not raw_val:
            continue
        vals = raw_val if isinstance(raw_val, list) else [raw_val]
        for item in vals[:10]:
            name = normalize_entity_name(str(item))
            if not name or len(name) < 2:
                continue
            eid = make_entity_id(etype, name)
            ensure_entity(eid, name, etype, "structured_metadata")
            add_rel(doc_node_id, rel_type, eid, "structured_metadata", 1.0)

    # 7. Deterministic pattern extraction from narrative text (distinct provenance!)
    full_text = f"{doc.title}\n{doc.content}"
    seen_tickets: Set[str] = set()
    for match in _TICKET_RE.findall(full_text):
        tkey = match.upper()
        if tkey in seen_tickets:
            continue
        seen_tickets.add(tkey)
        tid = make_entity_id("Issue", tkey)
        ensure_entity(tid, tkey, "Issue", "pattern_extracted")
        add_rel(doc_node_id, "MENTIONS", tid, "pattern_extracted", 0.85)

    for match in _PR_REF_RE.findall(full_text):
        pr_label = f"PR-{match}"
        pr_id = make_entity_id("Project", pr_label)
        ensure_entity(pr_id, pr_label, "Project", "pattern_extracted")
        add_rel(doc_node_id, "MENTIONS", pr_id, "pattern_extracted", 0.8)

    # Match full names of known Redwood employees mentioned in narrative body
    text_lower = full_text.lower()
    for emp_lower, emp_info in employee_lookup.items():
        if len(emp_lower) >= 6 and emp_lower in text_lower:
            pid = make_entity_id("Person", emp_info["name"])
            ensure_entity(
                pid,
                emp_info["name"],
                "Person",
                "pattern_extracted",
                {
                    "department": emp_info.get("department", ""),
                    "title": emp_info.get("title", ""),
                    "affiliation": "Redwood Inference",
                },
            )
            add_rel(doc_node_id, "MENTIONS", pid, "pattern_extracted", 0.8)

    return list(entities.values()), list(relationships.values())
