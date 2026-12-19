"use strict";
const $ = selector => document.querySelector(selector);
const {cases, indexes} = evidenceData;
const subjects = {
  acervo:"Acervo", agua:"Água", assembleia:"Assembleia", "biblioteca-faq":"Biblioteca",
  cozinha:"Cozinha", estatuto:"Estatuto", "faq-associacao":"Associação", "horta-turno":"Horta",
  mutirao:"Mutirão", "oficina-precos":"Oficina", plantio:"Plantio", transporte:"Transporte"
};
const featured = {
  "v1-q01":"Empréstimo", "v1-q04":"Catálogo", "v1-q12":"Quórum",
  "v1-q14":"Salas de leitura", "v1-q25":"Carteirinha", "v1-q37":"Consertos"
};
const picker = $("#question"), dialog = $("dialog"), system = matchMedia("(prefers-reduced-motion: reduce)");
const pad = n => String(n).padStart(2,"0");
const fmt = n => n.toLocaleString("pt-BR", {maximumFractionDigits:2});
let index = 0, cut = "sentence", order = "before", reduce = false;
function setMotion() {
  reduce = $("#reduce").checked || system.matches;
  document.documentElement.classList.toggle("reduced", reduce);
  $(".replay").hidden = reduce;
  if (reduce) document.getAnimations().forEach(a => a.cancel());
}
$("#reduce").checked = system.matches;
$("#reduce").onchange = setMotion;
system.addEventListener("change", () => {
  $("#reduce").checked = system.matches;
  setMotion();
});
setMotion();
$(".replay").onclick = () => {
  const figure = $(".figure");
  figure.replaceWith(figure.cloneNode(true));
};

function add(parent, tag, cls, value) {
  const elem = document.createElement(tag);
  if (cls) elem.className = cls;
  if (value != null) elem.textContent = value;
  parent.append(elem);
  return elem;
}
function show(title, info, body, explanation) {
  $("#title").textContent = title;
  $("#meta").textContent = info;
  $("#source").textContent = body;
  $("#why").textContent = explanation;
  dialog.showModal();
  dialog.scrollTop = 0;
}
function describe(row, chunk) {
  const info = "Documento " + chunk.doc_id + ".txt · Intervalo [" + chunk.start + ", " + chunk.end + ")";
  const why = "BM25 em " + row.before + "º lugar (" + fmt(row.bm25) + "). Após reordenar, " +
    row.after + "º lugar com " + row.score + (row.score === 1 ? " ponto." : " pontos.") + " Termos em comum — " +
    (row.terms.join(", ") || "nenhum") + ". Pares — " + (row.pairs.join(", ") || "nenhum") + ".";
  show(row.id, info, chunk.text, why);
}
function diff(row) {
  const n = row.before - row.after;
  if (order === "before" || n === 0) return "";
  return (n > 0 ? "↑" : "↓") + Math.abs(n);
}

function ranking(variant, pool, context) {
  const rank = $("#rank"), rows = [...variant.rows].sort((a,b) => a[order] - b[order]);
  const old = new Map(Array.from(rank.children, e => [e.dataset.key,e.getBoundingClientRect().top]));
  const field = order === "before" ? "bm25" : "score";
  $("#rankHint").textContent = order === "before"
    ? "Pontuação BM25 · Selecione para ler o trecho."
    : "Pontos por termos e pares · Setas indicam posições.";
  const max = Math.max(1, ...rows.map(r => r[field]));
  rank.replaceChildren();
  rows.forEach((row, i) => {
    const item = add(rank,"button","item");
    item.dataset.key = cut + "/" + row.id;
    item.setAttribute("aria-label", (i+1) + "º lugar, " + row.id + ", " + fmt(row[field]) +
      " pontos. " + (context.ids.includes(row.id) ? "Incluído no prompt. " : "") + "Ler trecho.");
    add(item,"span","num",pad(i+1));
    add(item,"span","name",row.id + (diff(row) ? " " + diff(row) : ""));
    const bar = add(add(item,"span","bar"),"i");
    bar.style.width = (100*row[field]/max) + "%";
    bar.style.animationDelay = (70 + i*42) + "ms";
    add(item,"span","score",fmt(row[field]));
    item.onclick = () => describe(row, pool[row.id]);
  });
  if (!reduce) Array.from(rank.children).forEach(item => {
    const dy = old.get(item.dataset.key) - item.getBoundingClientRect().top;
    if (dy) item.animate([{transform:"translateY("+dy+"px)"},{transform:"none"}],
      {duration:360,easing:"cubic-bezier(.2,.8,.24,1)"});
  });
}

function evidence(question, pool, context) {
  const quotes = $("#quotes"), n = context.found.filter(Boolean).length;
  const spans = question.passages;
  quotes.replaceChildren();
  $("#total").textContent = n + " de " + spans.length;
  $("#total").classList.toggle("partial", n < spans.length);
  spans.forEach((span,i) => {
    const sameDoc = chunk => chunk.doc_id === span.doc_id;
    const covers = chunk => sameDoc(chunk) && chunk.start <= span.start && chunk.end >= span.end;
    const winner = context.ids.find(id => covers(pool[id]));
    const quote = add(quotes,"article", winner ? "quote" : "quote miss");
    const top = add(quote,"div","sourceHead");
    add(top,"span","",winner || span.doc_id + ".txt");
    add(top,"span","",winner ? "No prompt" : Object.values(pool).some(covers) ? "Fora do top 2" : "Texto dividido");
    const text = add(quote,"p");
    if (winner) add(text,"mark","",span.passage);
    else text.textContent = span.passage;
  });
  const other = question[cut === "sentence" ? "fixed" : "sentence"][order];
  const alt = question[cut][order === "before" ? "after" : "before"];
  const count = ctx => ctx.found.filter(Boolean).length;
  let note = cut === "fixed" ? "Com o corte por frases, " : "Com o corte fixo, ";
  note += "o resultado " + (count(other) === n ? "também é " : "passa a ") + count(other) + " de " + spans.length + ". ";
  if (question.id === "v1-q01") note = "O corte fixo separa “di” de “as” em “dias”. A frase do prazo só conta quando aparece inteira em um dos dois trechos.";
  else if (count(alt) !== n) note += (order === "before" ? "Reordenar" : "Voltar ao BM25") +
    (count(alt) > n ? " recupera uma evidência." : " deixa uma evidência de fora.");
  else note += "Mudar a ordem mantém a contagem.";
  $("#explain").textContent = note;
  $("#live").textContent = question.question + " Evidências no contexto, " + $("#total").textContent + ". " + note;
}

function refresh(transition = false) {
  const question = cases[index], pool = indexes[cut], variant = question[cut], context = variant[order];
  $("#count").textContent = pad(index + 1) + " / " + cases.length;
  for (const opt of picker.options) opt.text = opt.dataset.subject + (Number(opt.value) === index ? "" : " · " + pad(Number(opt.value)+1));
  picker.value = index;
  $("#phrase").textContent = question.question;
  document.querySelectorAll("[data-cut], [data-order]").forEach(btn =>
    btn.setAttribute("aria-pressed", String(btn.dataset.cut === cut || btn.dataset.order === order)));
  ranking(variant, pool, context);
  evidence(question, pool, context);
  $("#promptBtn").onclick = () => show("Prompt preparado",context.ids.join(" + ") +
    " · " + context.chars + " caracteres nos trechos",context.prompt,
    "O experimento termina aqui. Nenhuma pergunta foi enviada a um modelo.");
  if (transition && !reduce) $("#phrase").animate([{opacity:0,transform:"translateY(-5px)"},{opacity:1,transform:"none"}],{duration:260});
  const full = cases.filter(q => q[cut][order].found.every(Boolean)).length;
  $("#aggregate").textContent = "Nesta configuração, " + full + " das " + cases.length +
    " perguntas têm todas as evidências no contexto. A pontuação mede a presença de texto, sem avaliar uma resposta gerada.";
}

function change(next) {
  index = (next + cases.length) % cases.length;
  refresh(true);
}
cases.forEach((q,i) => {
  const subject = featured[q.id] || subjects[q.passages[0].doc_id];
  const option = new Option(subject + " · " + pad(i+1), i);
  option.dataset.subject = subject;
  option.title = q.question;
  picker.add(option);
});
picker.onchange = () => change(Number(picker.value));
$('a[href="#metodo"]').onclick = () => { $("#metodo").open = true; };
$("#prev").onclick = () => change(index-1);
$("#next").onclick = () => change(index+1);
document.querySelectorAll("[data-cut], [data-order]").forEach(btn => {
  btn.onclick = () => {
    if (btn.getAttribute("aria-pressed") === "true") return;
    cut = btn.dataset.cut || cut;
    order = btn.dataset.order || order;
    refresh();
  };
});
document.querySelectorAll("[data-jump]").forEach(btn => {
  btn.onclick = () => {
    cut = "sentence";
    order = "before";
    change(cases.findIndex(q => q.id === btn.dataset.jump));
    picker.focus({preventScroll:true});
    $(".experiment").scrollIntoView({behavior:reduce ? "instant" : "smooth"});
  };
});
refresh();
