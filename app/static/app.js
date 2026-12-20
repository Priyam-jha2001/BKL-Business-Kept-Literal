const MODELS = {
  tuned: "Tuned &middot; local 1.5B + LoRA",
  hosted: "Hosted &middot; large cloud model",
  base: "Base &middot; local, no tuning",
};

const EXAMPLES = {
  "Follow-up": `Hi Priya,

Per my last email, just circling back on the vendor deck. Would be great to get a first draft over before Thursday's sync so we can align with Markus on the budget piece. I've attached last quarter's numbers for reference.

Also, could we push our 1:1 from Friday to Monday 10am?

No pressure on the deck if you're swamped, happy to take it offline!

Best,
Daniel`,
  "Meeting change": `Hi team,

Quick heads-up: the Q3 planning review moves from Wednesday 2pm to Thursday 11am, same room. Please update your calendars.

Thanks,
Sara`,
  "FYI only": `Hi all,

Just for your information: the office will be closed on Monday for maintenance. No action needed.

Best,
Tom`,
};

const CHARACTERS = [
  ["michael_scott", "Michael is reading your email out loud to the whole office..."],
  ["dwight_schrute", "Dwight is checking every deadline. Twice."],
  ["jim_halpert", "Jim is giving your email a long, patient look..."],
  ["pam_beesly", "Pam is picking out the parts that matter..."],
  ["angela_martin", "Angela is making sure nothing was invented..."],
  ["kevin_malone", "Kevin is counting the asks..."],
  ["oscar_martinez", "Oscar is fact-checking the summary..."],
  ["stanley_hudson", "Stanley is reading it. Please be patient."],
  ["phyllis_vance", "Phyllis is untangling the jargon..."],
  ["andy_bernard", "Andy is translating the buzzwords..."],
  ["kelly_kapoor", "Kelly is working out who is in this email..."],
  ["ryan_howard", "Ryan is turning it into plain English..."],
  ["jan_levinson", "Jan is looking for the real request..."],
];

function escapeHtml(value) {
  const div = document.createElement("div");
  div.textContent = value ?? "";
  return div.innerHTML;
}

function asArray(value) {
  return Array.isArray(value) ? value : [];
}

function parseAnswer(text) {
  try {
    return JSON.parse(text.slice(text.indexOf("{"), text.lastIndexOf("}") + 1));
  } catch {
    return null;
  }
}

async function askModel(model, email) {
  const start = performance.now();
  const response = await fetch("/v1/chat/completions", {
    method: "POST",
    headers: { "Content-Type": "application/json" },
    body: JSON.stringify({ model, messages: [{ role: "user", content: email }] }),
  });
  if (!response.ok) throw new Error(`HTTP ${response.status}`);
  const data = await response.json();
  return { answer: parseAnswer(data.choices[0].message.content), seconds: (performance.now() - start) / 1000 };
}

function list(items, format) {
  if (!items.length) return '<p class="muted">None</p>';
  return "<ul>" + items.map((item) => `<li>${format(item)}</li>`).join("") + "</ul>";
}

function renderAnswer(answer) {
  if (!answer) return '<p class="error">The model did not return valid JSON.</p>';
  const asks = asArray(answer.asks);
  const meetings = asArray(answer.meetings);
  const shared = asArray(answer.shared);
  const people = asArray(answer.people);
  const reply = answer.needs_reply ? '<span class="badge reply">Needs a reply</span>' : '<span class="badge">No reply needed</span>';
  return `
    <div>${reply}<span class="badge">${asks.length} ask(s) &middot; ${meetings.length} meeting(s)</span></div>
    <p class="summary">${escapeHtml(answer.summary)}</p>
    <h3>Asks for you</h3>
    ${list(asks, (a) => `${escapeHtml(a.task)}<br><small>Owner: ${escapeHtml(a.owner ?? "not stated")} &middot; Due: ${escapeHtml(a.due ?? "not stated")}</small>`)}
    <h3>Meetings</h3>
    ${list(meetings, (m) => `${escapeHtml(m.what)} &middot; ${escapeHtml(m.when ?? "time not stated")}${m.change ? " (changed)" : ""}`)}
    <h3>Shared in this email</h3>
    ${list(shared, (s) => escapeHtml(s))}
    <h3>People</h3>
    ${people.length ? people.map((p) => `<span class="chip">${escapeHtml(p)}</span>`).join("") : '<p class="muted">None</p>'}`;
}

const ROTATE_MS = 3000;
let rotateTimer = null;

function shuffled(items) {
  return [...items].sort(() => Math.random() - 0.5);
}

function showCharacter([file, line]) {
  const card = document.querySelector(".overlay-card");
  const img = document.getElementById("overlay-img");
  img.hidden = false;
  img.src = `characters/${file}.png`;
  document.getElementById("overlay-line").textContent = line;
  card.classList.remove("pop");
  void card.offsetWidth;
  card.classList.add("pop");
}

function startOverlay() {
  const order = shuffled(CHARACTERS);
  let i = 0;
  showCharacter(order[0]);
  rotateTimer = setInterval(() => { i += 1; showCharacter(order[i % order.length]); }, ROTATE_MS);
  setOverlayStatus("");
  document.getElementById("overlay").hidden = false;
}

function setOverlayStatus(text) {
  document.getElementById("overlay-status").textContent = text;
}

function stopOverlay() {
  clearInterval(rotateTimer);
  document.getElementById("overlay").hidden = true;
}

async function answerHtml(model, email) {
  try {
    const { answer, seconds } = await askModel(model, email);
    return renderAnswer(answer) + `<p class="footer">Answered by ${MODELS[model]} in ${seconds.toFixed(1)} s</p>`;
  } catch (error) {
    return `<p class="error">Request failed: ${escapeHtml(error.message)}</p>`;
  }
}

function initIntro() {
  if (!document.documentElement.classList.contains("intro")) return;
  const intro = document.getElementById("intro");
  intro.onclick = () => {
    const logo = document.getElementById("intro-logo");
    const from = logo.getBoundingClientRect();
    const to = document.querySelector(".logo img").getBoundingClientRect();
    const dx = to.left + to.width / 2 - (from.left + from.width / 2);
    const dy = to.top + to.height / 2 - (from.top + from.height / 2);
    logo.style.transform = `translate(${dx}px, ${dy}px) scale(${to.width / from.width})`;
    intro.classList.add("leaving");
    sessionStorage.setItem("introSeen", "1");
    setTimeout(() => document.documentElement.classList.remove("intro"), 900);
  };
}

function initSimplify() {
  const emailBox = document.getElementById("email");
  const button = document.getElementById("simplify");
  const result = document.getElementById("result");
  for (const [name, text] of Object.entries(EXAMPLES)) {
    const chip = document.createElement("button");
    chip.textContent = name;
    chip.onclick = () => { emailBox.value = text; };
    document.getElementById("examples").append(chip);
  }
  button.onclick = async () => {
    const model = document.querySelector("input[name=model]:checked").value;
    sessionStorage.setItem("email", emailBox.value);
    button.disabled = true;
    startOverlay();
    result.innerHTML = await answerHtml(model, emailBox.value);
    stopOverlay();
    button.disabled = false;
  };
}

async function initCompare() {
  const email = sessionStorage.getItem("email");
  document.getElementById("original-email").textContent = email || "";
  if (!email) {
    document.getElementById("note").textContent = "Paste an email on the Simplify screen first.";
    return;
  }
  const models = Object.keys(MODELS);
  startOverlay();
  for (const [done, model] of models.entries()) {
    setOverlayStatus(`${done} of ${models.length} answers ready`);
    document.getElementById(`result-${model}`).innerHTML = await answerHtml(model, email);
  }
  stopOverlay();
}
