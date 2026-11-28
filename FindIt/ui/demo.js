"use strict";
const el = id => document.getElementById(id);
const form = el("lookup");
const fields = ["category", "colour", "location"];
const labels = {category:"Category", colour:"Colour", location:"Location", day:"Day"};
const modelName = {A:"Keywords", B:"MiniLM", D:"DeepSeek Flash"};
const modelHelp = {A:"Keywords and fuzzy matching run on this computer.",
  B:"MiniLM ranks the registry on this computer.",
  D:"Use fictional reports only. Searching sends this report and the full synthetic registry to DeepSeek for independent ranking."};
let settings;
let followUp = null;
function option(select, label, value) {
  const opt = document.createElement("option");
  opt.value = value;
  opt.textContent = label;
  select.appendChild(opt);
}
function refreshSamples() {
  const select = el("sample");
  select.replaceChildren();
  settings.samples.forEach((q, i) => option(select, (i + 1) + ". " + q.text, i));
}
function resetResults(message, warning = false) {
  el("pair").replaceChildren();
  el("pair").hidden = true;
  el("browse").hidden = true;
  el("browse").onclick = null;
  el("result-heading").textContent = "Candidate records";
  el("list").replaceChildren();
  el("notice").textContent = message;
  el("message").dataset.state = warning ? "warn" : "idle";
  el("metrics").hidden = true;
  el("followup").hidden = true;
  el("count").textContent = "";
}
function add(parent, tag, className, text) {
  const n = document.createElement(tag);
  n.className = className;
  n.textContent = text;
  parent.appendChild(n);
  return n;
}
function display(response, query) {
  if (response.status === "unavailable") return resetResults(response.message, true);
  const cloud = query.method === "D";
  const low = response.status === "low";
  const tentative = response.status === "tentative";
  let message = "Review the candidates and their recorded details with a staff member.";
  if (low && !cloud) {
    const weak = response.score < response.policy.score;
    const tied = response.gap < response.policy.gap;
    let reason = weak ? "The best match scored below the required minimum." :
                        "Two records scored too similarly to distinguish them.";
    if (weak && tied) reason += " The two leading records also scored almost equally.";
    const tip = el("metadata").checked ? "Add a distinctive marking or another detail you remember." :
                                         "Turn on item details or add a distinctive marking.";
    message = "No confident shortlist. " + reason + " " + tip;
  }
  if (tentative) message = "For manual review only. These records fall below the shortlist criteria. Check their distinguishing details with campus staff.";
  if (cloud) {
    if (low) message = "DeepSeek found too little distinguishing evidence. Add a detail or browse DeepSeek’s tentative ranking.";
    else if (tentative) message = "DeepSeek’s tentative ranking for manual inspection.";
    else message = "DeepSeek selected these records by searching the full synthetic registry. Check the details with a staff member.";
  }
  resetResults(message, low || tentative);
  el("result-heading").textContent = modelName[query.method] + " results";
  if (tentative) el("result-heading").textContent = modelName[query.method] + " tentative matches";
  if (low) {
    el("browse").hidden = false;
    el("browse").onclick = () => display({...response, status:"tentative", candidates:response.ranked}, query);
  }
  const fixed = x => Number(x).toFixed(3);
  el("metrics").hidden = cloud;
  el("message").dataset.state = (low || tentative) ? "warn" : "matches";
  el("metrics").replaceChildren();
  for (const [name, value, minimum] of (cloud ? [] : [
    ["Leading score", response.score, response.policy.score],
    ["Lead over second", response.gap, response.policy.gap]
  ])) {
    const column = add(el("metrics"), "div", "", "");
    add(column, "dt", "", name);
    const reading = add(column, "dd", "", fixed(value));
    add(reading, "small", "", "min. " + fixed(minimum));
  }
  el("count").textContent = response.candidates.length + " shown";
  if (low && response.follow_up) {
    const field = response.follow_up;
    const question = {category:"What type of item is it?", colour:"What colour is it?",
      location:"Where might you have lost it?", day:"On which day did you lose it?"}[field];
    el("followup").textContent = question + " Add " + labels[field].toLowerCase();
    el("followup").hidden = false;
    el("followup").onclick = () => {
      followUp = field;
      el(field).focus();
      el("followup").hidden = true;
      el("notice").textContent = "Add the detail if you know it, then search again.";
    };
  }
  response.candidates.forEach((record, index) => {
    const row = document.createElement("li"), head = add(row, "div", "line", "");
    add(head, "span", "rank", String(index + 1).padStart(2, "0"));
    add(head, "span", "record", record.id);
    if (!cloud) add(head, "span", "score", "Score " + fixed(record.score));
    add(row, "p", "description", record.text);
    const attributes = Object.entries(labels).filter(([key]) => record[key] !== null && record[key] !== undefined);
    add(row, "p", "detail", attributes.map(([key, label]) => label + " · " + record[key]).join("   /   "));
    const evidence = Object.entries(record.evidence);
    if (evidence.length) {
      const panel = document.createElement("details");
      panel.className = "comparison";
      add(panel, "summary", "", "Compared details (" + evidence.length + ")");
      const table = add(panel, "table", "", "");
      table.setAttribute("aria-label", "Details compared for " + record.id);
      const header = add(add(table, "thead", "", ""), "tr", "", "");
      for (const title of ["Field", "Your report", "Found record", "Agreement"]) {
        add(header, "th", "", title).scope = "col";
      }
      const body = add(table, "tbody", "", "");
      for (const [key, data] of evidence) {
        const tr = add(body, "tr", "", "");
        add(tr, "th", "", labels[key] || key).scope = "row";
        add(tr, "td", "", String(data.query));
        add(tr, "td", "", String(data.record));
        add(tr, "td", "", data.agreement === 1 ? "Exact" : data.agreement === 0 ? "Different" : "Partial");
      }
      row.appendChild(panel);
    }
    el("list").appendChild(row);
  });
}
function setFieldsEnabled() {
  const enabled = el("metadata").checked;
  el("fields").hidden = !enabled;
  el("fields").disabled = !enabled;
}
function loadQuery(q) {
  version++;
  stopLoading();
  followUp = null;
  el("description").value = q.text;
  for (const key of [...fields, "day"]) el(key).value = q[key] ?? "";
}
el("load").addEventListener("click", () => {
  const sample = settings.samples[Number(el("sample").value)];
  loadQuery(sample);
  if ([...fields, "day"].some(key => sample[key] != null)) {
    el("metadata").checked = true;
    setFieldsEnabled();
  }
  el("examples").open = false;
  el("description").focus();
  resetResults("Sample loaded. Search the registry to review its candidates.");
});
el("metadata").addEventListener("change", setFieldsEnabled);
const mac = /Mac|iPad|iPhone/.test(navigator.platform);
el("shortcut").textContent = mac ? "⌘ ↵" : "Ctrl ↵";
form.addEventListener("keydown", event => {
  if (event.key === "Enter" && (event.metaKey || event.ctrlKey) && !event.isComposing) {
    event.preventDefault();
    if (!el("search").disabled) form.requestSubmit();
  }
});
let version = 0;
function stopLoading() {
  el("search").disabled = !settings;
  el("compare").disabled = !settings;
  el("results").setAttribute("aria-busy", "false");
}
form.addEventListener("input", event => {
  if (event.target.id === "sample") return;
  if (event.target.name === "method") el("model-help").textContent = modelHelp[event.target.value];
  if (event.target.name === "method" || ["description","metadata"].includes(event.target.id)) followUp = null;
  version++;
  stopLoading();
  resetResults("Search the registry to update the candidates.");
});
form.addEventListener("submit", event => {
  event.preventDefault();
  const body = {text:el("description").value, method:form.elements.method.value, metadata:el("metadata").checked,
                allow_follow_up:followUp === null};
  if (body.metadata) {
    for (const key of fields) body[key] = el(key).value || null;
    body.day = el("day").value ? Number(el("day").value) : null;
  }
  if (event.submitter === el("compare")) compareModels(body);
  else runSearch(body);
});
async function fetchResult(body) {
  const start = performance.now();
  try {
    const res = await fetch("/api/search", {
      method:"POST", headers:{"Content-Type":"application/json"}, body:JSON.stringify(body)
    });
    const result = await res.json();
    if (!res.ok) throw new Error(result.message || "Search failed.");
    return {...result, elapsed:(performance.now() - start) / 1000};
  } catch (error) {
    return {status:"unavailable", message:error.message || "Search could not finish."};
  }
}
async function compareModels(query) {
  const submitted = ++version;
  el("search").disabled = true;
  el("compare").disabled = true;
  resetResults("Both models are searching the same registry independently.");
  el("message").dataset.state = "loading";
  el("results").setAttribute("aria-busy", "true");
  el("result-heading").textContent = "Model comparison";
  el("pair").hidden = false;
  const panels = ["B","D"].map(method => {
    const panel = add(el("pair"), "section", "pair-panel", "");
    add(panel, "h3", "", modelName[method]);
    const pending = add(panel, "p", "", "Searching…");
    return {method, panel, pending};
  });
  await Promise.all(panels.map(async ({method, panel, pending}) => {
    const result = await fetchResult({...query, method});
    if (version !== submitted) return;
    pending.remove();
    if (result.status === "unavailable") {
      add(panel, "p", "", result.message);
      return;
    }
    const shown = new Set(result.candidates.map(x => x.id));
    add(panel, "p", "pair-stat", shown.size + " automatically shown · " + result.elapsed.toFixed(2) + " s");
    const ol = add(panel, "ol", "", "");
    result.ranked.forEach(row => {
      const li = add(ol, "li", "", "");
      add(li, "strong", "", row.id);
      add(li, "span", "choice", shown.has(row.id) ? "Shown" : "Tentative");
      add(li, "p", "", row.text);
    });
  }));
  if (version === submitted) {
    el("notice").textContent = "Top five in rank order. Shown marks an automatic suggestion. Times include this browser request.";
    el("message").dataset.state = "matches";
    stopLoading();
  }
}
async function runSearch(body) {
  const submitted = ++version;
  el("search").disabled = true;
  el("compare").disabled = true;
  document.querySelector(".results").setAttribute("aria-busy", "true");
  resetResults(body.method === "D" && !body.browse_tentative ? "DeepSeek is searching the full registry…" : "Searching the campus registry…");
  el("message").dataset.state = "loading";
  try {
    const res = await fetch("/api/search", {method:"POST",headers:{"Content-Type":"application/json"},body:JSON.stringify(body)});
    const data = await res.json();
    if (version !== submitted) return;
    if (!res.ok) resetResults(data.message || "Search could not finish.", true);
    else {
      display(data, body);
      if (body.browse_tentative) el("result-heading").focus({preventScroll:true});
      if (window.matchMedia("(max-width:870px)").matches) {
        el("result-heading").focus({preventScroll:true});
        el("results").scrollIntoView({block:"start"});
      }
    }
  } catch {if (version === submitted) resetResults("The local server could not be reached.", true);}
  finally {
    if (version === submitted) stopLoading();
  }
}
(async () => {
  try {
    const res = await fetch("/api/settings");
    if (!res.ok) throw new Error();
    settings = await res.json();
    for (const name of fields) {
      option(el(name), "Unknown", "");
      settings.fields[name].forEach(value => option(el(name), value, value));
    }
    refreshSamples();
    stopLoading();
  } catch {resetResults("The local registry could not be loaded. Check the server terminal and reload.", true);}
})();
