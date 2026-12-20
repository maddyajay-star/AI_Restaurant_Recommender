"use strict";

// The page talks to /api/options and /api/recommend. Every piece of text from the server (restaurant
// names, cuisines, the model's explanations) goes in with textContent or a text node, never as HTML.
// tests/test_web_page.py fails if this file ever gains a way to build HTML from a string.

const $ = (id) => document.getElementById(id);
const state = { chosen: [], cuisines: [], busy: false, ready: false };

/** A DOM element with text and attributes. Children can be elements or plain strings (made into text nodes). */
function el(tag, props = {}, ...children) {
  const node = document.createElement(tag);
  for (const [key, value] of Object.entries(props)) {
    if (key === "text") node.textContent = value;
    else if (key === "class") node.className = value;
    else node.setAttribute(key, value);
  }
  for (const child of children) if (child !== null && child !== undefined) node.append(child);
  return node;
}

function clear(node) {
  node.replaceChildren();
}

// --- The form --------------------------------------------------------------------------------

function fillOptions(options) {
  const location = $("location");
  clear(location);
  for (const name of options.locations) location.append(el("option", { value: name, text: name }));
  location.value = options.defaults.location;
  location.disabled = false;

  const budgets = $("budgets");
  clear(budgets);
  for (const budget of options.budgets) {
    const input = el("input", { type: "radio", name: "budget", value: budget.value });
    if (budget.value === options.defaults.budget) input.checked = true;
    budgets.append(el("label", {}, input, budget.label));
  }

  const extras = $("extras");
  clear(extras);
  for (const extra of options.extras) {
    extras.append(el("label", {}, el("input", { type: "checkbox", name: "extra", value: extra.value }), extra.label));
  }

  state.cuisines = options.cuisines;
  const list = $("cuisine-list");
  clear(list);
  for (const name of options.cuisines) list.append(el("option", { value: name }));

  $("free-text").maxLength = options.free_text_max;
  $("rating").value = String(options.defaults.min_rating);
  $("rating-out").textContent = Number($("rating").value).toFixed(1);
  state.ready = true;
  $("submit").disabled = false;
}

function renderChosenCuisines() {
  const list = $("chosen-cuisines");
  clear(list);
  for (const name of state.chosen) {
    const remove = el("button", { type: "button", class: "link", "aria-label": `Remove ${name}` }, "Remove");
    remove.addEventListener("click", () => {
      state.chosen = state.chosen.filter((c) => c !== name);
      renderChosenCuisines();
    });
    list.append(el("li", {}, el("span", { text: name }), remove));
  }
}

function addCuisine() {
  const input = $("cuisine-input");
  const hint = $("cuisine-hint");
  const typed = input.value.trim();
  hint.hidden = true;
  if (!typed) return;
  const match = state.cuisines.find((c) => c.toLowerCase() === typed.toLowerCase());
  if (!match) {
    hint.textContent = `"${typed}" is not in the list. Pick one of the suggestions.`;
    hint.hidden = false;
    return;
  }
  if (!state.chosen.includes(match)) state.chosen.push(match);
  input.value = "";
  renderChosenCuisines();
}

function readPreferences() {
  const budget = document.querySelector('input[name="budget"]:checked');
  return {
    location: $("location").value,
    budget: budget ? budget.value : "medium",
    cuisines: state.chosen.slice(),
    min_rating: Number($("rating").value),
    include_unrated: $("unrated").checked,
    extras: Array.from(document.querySelectorAll('input[name="extra"]:checked')).map((box) => box.value),
    free_text: $("free-text").value,
  };
}

// --- Showing results --------------------------------------------------------------------------

function show(...nodes) {
  const results = $("results");
  clear(results);
  for (const node of nodes) results.append(node);
}

function line(label, text) {
  return el("p", {}, el("span", { class: "label", text: `${label} ` }), text);
}

function renderCard(pick) {
  const header = el(
    "header",
    {},
    el("div", {}, el("h3", { text: `${pick.rank}. ${pick.name}` }), el("p", { class: "place", text: pick.place })),
    el("div", { class: "right" }, el("p", { class: "label", text: pick.rating }), el("p", { text: pick.cost })),
  );
  const card = el("article", { class: "card" }, header);
  if (pick.tags.length) card.append(el("p", { class: "tags", text: pick.tags.join(" · ") }));
  card.append(el("p", { text: pick.explanation }));
  if (pick.matches.length) card.append(line("Matches:", pick.matches.join(", ")));
  if (pick.guesses.length) card.append(line("Guessed, not in the data:", pick.guesses.join(", ")));
  for (const caveat of pick.caveats) card.append(line("Note:", caveat));
  return card;
}

function renderWarning(relaxations) {
  if (!relaxations.length) return null;
  const items = el("ul", {});
  for (const message of relaxations) items.append(el("li", { text: message }));
  return el("div", { class: "warning", role: "status" }, el("strong", { text: "Some limits were relaxed to find enough matches" }), items);
}

function renderOk(view) {
  const head = el(
    "div",
    { class: "results-head" },
    el("div", {}, el("h2", { text: "Picks" }), el("p", { class: "meta", text: view.heading })),
    el("p", { class: "meta", text: view.source_label }),
  );
  const nodes = [head];
  if (view.notice) {
    nodes.push(el("div", { class: "info", role: "status" }, el("strong", { text: view.notice.headline }), el("p", { text: view.notice.detail })));
  }
  nodes.push(renderWarning(view.relaxations));
  if (view.few_results_note) nodes.push(el("p", { class: "info", text: view.few_results_note }));
  if (view.summary) nodes.push(el("p", { class: "summary", text: view.summary }));
  for (const pick of view.picks) nodes.push(renderCard(pick));
  show(...nodes.filter(Boolean));
}

function applySuggestion(action) {
  if (action === "anywhere") {
    const location = $("location");
    const anywhere = Array.from(location.options).find((o) => o.value.startsWith("Anywhere"));
    if (anywhere) location.value = anywhere.value;
  } else if (action === "unrated") {
    $("unrated").checked = true;
  }
  submit();
}

function renderEmpty(view) {
  const box = el("div", { class: "empty" }, el("h2", { text: view.title || view.message || "No restaurants found." }));
  if (view.title && view.message) box.append(el("p", { text: view.message }));
  if (view.relaxations.length) box.append(el("p", { class: "meta", text: `Already tried: ${view.relaxations.join("; ")}` }));
  if (view.suggestions.length) {
    box.append(el("p", { class: "label", text: "Try one of these" }));
    for (const suggestion of view.suggestions) {
      if (suggestion.action) {
        const button = el("button", { type: "button", text: suggestion.text });
        button.addEventListener("click", () => applySuggestion(suggestion.action));
        box.append(button);
      } else {
        box.append(el("p", { text: suggestion.text }));
      }
    }
  }
  show(box);
}

function renderProblem(message, problems) {
  const box = el("div", { class: "warning", role: "alert" }, el("strong", { text: message }));
  if (problems && problems.length) {
    const items = el("ul", {});
    for (const problem of problems) items.append(el("li", { text: problem }));
    box.append(items);
  }
  show(box);
}

// --- Running a search -------------------------------------------------------------------------

function setBusy(busy) {
  state.busy = busy;
  $("submit").disabled = busy || !state.ready;
  $("submit").textContent = busy ? "Searching…" : "Find restaurants";
  $("results").setAttribute("aria-busy", busy ? "true" : "false");
}

async function submit() {
  if (state.busy || !state.ready) return;
  setBusy(true);
  show(el("p", { class: "info", text: "Finding restaurants. A search with AI explanations takes about 7 seconds." }));
  try {
    const reply = await fetch("/api/recommend", {
      method: "POST",
      headers: { "Content-Type": "application/json" },
      body: JSON.stringify(readPreferences()),
    });
    let body = null;
    try {
      body = await reply.json();
    } catch (_) {
      body = null;
    }
    if (reply.ok && body) {
      if (body.status === "ok") renderOk(body);
      else renderEmpty(body);
    } else {
      renderProblem((body && body.error) || "Something went wrong. Please try again.", body && body.problems);
    }
  } catch (_) {
    renderProblem("Could not reach the server. Check your connection and try again.");
  } finally {
    setBusy(false);
    const results = $("results");
    results.focus({ preventScroll: true }); // keyboard and screen-reader users land on the results
    if (window.matchMedia("(max-width: 899px)").matches) results.scrollIntoView({ block: "start" }); // one column: bring them into view
  }
}

// --- Start-up ---------------------------------------------------------------------------------

async function start() {
  $("rating").addEventListener("input", () => {
    $("rating-out").textContent = Number($("rating").value).toFixed(1);
  });
  $("add-cuisine").addEventListener("click", addCuisine);
  $("cuisine-input").addEventListener("keydown", (event) => {
    if (event.key === "Enter") {
      event.preventDefault(); // Enter adds the cuisine; it does not send the form
      addCuisine();
    }
  });
  $("search-form").addEventListener("submit", (event) => {
    event.preventDefault();
    submit();
  });
  try {
    const reply = await fetch("/api/options");
    const body = await reply.json();
    if (!reply.ok) throw new Error(body.error || "not ready");
    fillOptions(body);
  } catch (_) {
    renderProblem("The service is not ready. Please try again later.");
  }
}

start();
