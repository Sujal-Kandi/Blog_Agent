const API_URL = 'https://blog-agent-699e.onrender.com';
let selectedLength = 'medium';
let progressTimers = [];
let _lastTopic = '';
let _elapsedInterval = null;
let _elapsedSeconds = 0;

const STEP_LABELS = [
  "Planning the blog...",
  "Analyzing competitor gap...",
  "Researching the topic...",
  "Extracting verified facts...",
  "Writing first draft...",
  "Critiquing and rewriting...",
  "Generating SEO and scoring...",
  "Removing clichés and citations...",
  "Preparing the final blog..."
]; // store topic so PDF filename survives resetForm()

// ── Audience inference ────────────────────────────────────────────────────────
// Maps topic keywords to a sensible default audience + placeholder example.
const AUDIENCE_RULES = [
  { keywords: ['cricket','ipl','test match','odi','t20','kohli','rohit','bumrah','dhoni','sachin','virat','batting','bowling','wicket','runs'], audience: 'Cricket fans and sports enthusiasts',   placeholder: 'e.g. Cricket fans who follow IPL and international matches' },
  { keywords: ['football','soccer','premier league','la liga','fifa','messi','ronaldo','neymar','goal','transfer'], audience: 'Football fans and sports enthusiasts',    placeholder: 'e.g. Football fans who follow the Premier League' },
  { keywords: ['basketball','nba','lebron','kobe','curry','dunk','playoffs'],                                       audience: 'Basketball fans and NBA followers',          placeholder: 'e.g. NBA fans who follow player stats and team dynamics' },
  { keywords: ['startup','saas','venture capital','founder','product market fit','b2b','churn','mrr','arr'],        audience: 'Startup founders and early-stage entrepreneurs', placeholder: 'e.g. First-time founders building a SaaS product' },
  { keywords: ['business','marketing','sales','revenue','customer','brand','strategy','cmo','ceo'],                 audience: 'Business professionals and managers',       placeholder: 'e.g. Mid-level managers and marketing leads' },
  { keywords: ['ai','machine learning','llm','gpt','neural network','deep learning','data science','python','coding','developer','software'], audience: 'Developers and tech professionals', placeholder: 'e.g. Software engineers curious about AI trends' },
  { keywords: ['diet','weight loss','nutrition','calories','intermittent fasting','keto','protein','gut','metabolism'], audience: 'Health-conscious adults',               placeholder: 'e.g. People aged 25-40 trying to improve their diet' },
  { keywords: ['gym','workout','fitness','exercise','strength training','muscle','cardio','running'],               audience: 'Fitness enthusiasts and gym-goers',          placeholder: 'e.g. People who work out 3-4 times a week' },
  { keywords: ['sleep','stress','anxiety','mental health','mindfulness','meditation','burnout','therapy'],          audience: 'Adults dealing with stress and mental wellness', placeholder: 'e.g. Working adults dealing with burnout or poor sleep' },
  { keywords: ['history','empire','war','ancient','civilisation','century','dynasty','revolution'],                 audience: 'History enthusiasts and curious readers',    placeholder: 'e.g. Readers who enjoy learning about world history' },
  { keywords: ['philosophy','stoic','buddhism','hinduism','ethics','consciousness','meaning','existential'],        audience: 'Curious readers interested in ideas and philosophy', placeholder: 'e.g. People who enjoy reading about philosophy and meaning' },
  { keywords: ['science','physics','biology','chemistry','climate','space','nasa','evolution','quantum'],           audience: 'Curious general readers interested in science', placeholder: 'e.g. People who enjoy science journalism and explainers' },
  { keywords: ['money','invest','stock','crypto','bitcoin','personal finance','savings','retirement','tax'],        audience: 'Young adults managing personal finances',    placeholder: 'e.g. People in their 20s and 30s building their savings' },
  { keywords: ['travel','destination','itinerary','backpack','culture','visa','flight','hotel'],                    audience: 'Travel enthusiasts and adventure seekers',   placeholder: 'e.g. People who travel 2-4 times a year' },
  { keywords: ['movie','film','series','netflix','streaming','director','actor','oscars','review'],                 audience: 'Movie and TV series fans',                   placeholder: 'e.g. Avid streamers and cinema lovers' },
  { keywords: ['book','author','novel','reading','literature','fiction','nonfiction'],                             audience: 'Avid readers and book lovers',                placeholder: 'e.g. People who read 10+ books a year' },
];

function inferAudience(topic) {
  const lo = topic.toLowerCase();
  for (const rule of AUDIENCE_RULES) {
    if (rule.keywords.some(kw => lo.includes(kw))) {
      return rule.audience;
    }
  }
  return 'general readers';
}

function updateAudiencePlaceholder(topic) {
  const lo = topic.toLowerCase();
  const input = document.getElementById('audienceInput');
  for (const rule of AUDIENCE_RULES) {
    if (rule.keywords.some(kw => lo.includes(kw))) {
      input.placeholder = rule.placeholder;
      return;
    }
  }
  input.placeholder = 'e.g. Curious adults who want to understand this topic deeply';
}


// ── Field error helpers ───────────────────────────────────────────────────────

function showFieldError(field, message) {
  const inputId  = field === 'audience' ? 'audienceInput' : 'topicInput';
  const errorId  = field === 'audience' ? 'audienceError' : 'topicError';
  const inputEl  = document.getElementById(inputId);
  const errorEl  = document.getElementById(errorId);
  if (inputEl)  { inputEl.classList.remove('review'); inputEl.classList.add('error'); }
  if (errorEl)  { errorEl.textContent = message; errorEl.classList.remove('hidden', 'field-review'); errorEl.classList.add('field-error'); }
  if (inputEl)  { inputEl.focus(); }
}

function showFieldReview(field, message) {
  const inputId  = field === 'audience' ? 'audienceInput' : 'topicInput';
  const errorId  = field === 'audience' ? 'audienceError' : 'topicError';
  const inputEl  = document.getElementById(inputId);
  const errorEl  = document.getElementById(errorId);
  if (inputEl)  { inputEl.classList.remove('error'); inputEl.classList.add('review'); }
  if (errorEl)  { errorEl.textContent = message; errorEl.classList.remove('hidden', 'field-error'); errorEl.classList.add('field-review'); }
  if (inputEl)  { inputEl.focus(); }
}

function clearFieldErrors() {
  ['topicInput', 'audienceInput'].forEach(id => {
    const el = document.getElementById(id);
    if (el) { el.classList.remove('error', 'review'); }
  });
  ['topicError', 'audienceError'].forEach(id => {
    const el = document.getElementById(id);
    if (el) { el.textContent = ''; el.classList.add('hidden'); el.classList.remove('field-error', 'field-review'); }
  });
}
fetch(`${API_URL}/docs`).catch(() => {});

// Re-enable generate button on load — guards against stuck state after refresh
window.addEventListener('load', () => {
  const btn = document.getElementById('generateBtn');
  if (btn) {
    btn.disabled = false;
    document.getElementById('btnText').textContent = 'Generate Blog';
  }
  hide('progressSection');
  hide('outputSection');
  show('formSection');

  // Update audience placeholder as the user types a topic
  const topicInput = document.getElementById('topicInput');
  if (topicInput) {
    topicInput.addEventListener('input', () => {
      updateAudiencePlaceholder(topicInput.value.trim());
      topicInput.classList.remove('error', 'review');
      const err = document.getElementById('topicError');
      if (err) { err.textContent = ''; err.classList.add('hidden'); }
      // Character counter
      const counter = document.getElementById('topicCounter');
      if (counter) {
        const len = topicInput.value.length;
        counter.textContent = `${len} / 300`;
        counter.classList.remove('warn', 'limit');
        if (len >= 290) counter.classList.add('limit');
        else if (len >= 250) counter.classList.add('warn');
      }
    });
  }
  const audienceInput = document.getElementById('audienceInput');
  if (audienceInput) {
    audienceInput.addEventListener('input', () => {
      audienceInput.classList.remove('error', 'review');
      const err = document.getElementById('audienceError');
      if (err) { err.textContent = ''; err.classList.add('hidden'); }
    });
  }
});

function selectLength(length) {
  selectedLength = length;
  document.querySelectorAll('.pill').forEach(p => p.classList.remove('active'));
  document.querySelector(`[data-length="${length}"]`).classList.add('active');
}

function show(id) { document.getElementById(id).classList.remove('hidden'); }
function hide(id) { document.getElementById(id).classList.add('hidden'); }

function setStep(n, status) {
  const step = document.getElementById(`step${n}`);
  if (!step) return;
  step.className = 'step ' + status;
  // Update dynamic heading to current active step
  if (status === 'active') {
    const titleEl = document.getElementById('progressTitle');
    if (titleEl && STEP_LABELS[n - 1]) titleEl.textContent = STEP_LABELS[n - 1];
  }
}

function startElapsedTimer() {
  _elapsedSeconds = 0;
  const timerEl = document.getElementById('elapsedTimer');
  if (timerEl) timerEl.textContent = '0:00';
  if (_elapsedInterval) clearInterval(_elapsedInterval);
  _elapsedInterval = setInterval(function() {
    _elapsedSeconds++;
    const m = Math.floor(_elapsedSeconds / 60);
    const s = String(_elapsedSeconds % 60).padStart(2, '0');
    const el = document.getElementById('elapsedTimer');
    if (el) el.textContent = m + ':' + s;
  }, 1000);
}

function stopElapsedTimer() {
  clearInterval(_elapsedInterval);
  _elapsedInterval = null;
}

function clearProgressTimers() {
  progressTimers.forEach(clearTimeout);
  progressTimers = [];
  stopElapsedTimer();
}

function resetForm() {
  clearProgressTimers();
  clearFieldErrors();
  hide('outputSection');
  hide('progressSection');
  show('formSection');
  const topicEl = document.getElementById('topicInput');
  const audienceEl = document.getElementById('audienceInput');
  if (topicEl) { topicEl.value = ''; topicEl.blur(); }
  if (audienceEl) { audienceEl.value = ''; audienceEl.blur(); }
  const counter = document.getElementById('topicCounter');
  if (counter) { counter.textContent = '0 / 300'; counter.classList.remove('warn', 'limit'); }
  const titleEl = document.getElementById('progressTitle');
  if (titleEl) titleEl.textContent = 'Planning the blog...';
  const btn = document.getElementById('generateBtn');
  if (btn) { btn.disabled = false; document.getElementById('btnText').textContent = 'Generate Blog'; }
  for (let i = 1; i <= 9; i++) setStep(i, '');
  window.scrollTo({ top: 0, behavior: 'smooth' });
}

async function generateBlog() {
  const topic = document.getElementById('topicInput').value.trim();
  let audience = document.getElementById('audienceInput').value.trim();

  clearFieldErrors();

  if (!topic) {
    showFieldError('topic', 'We need a topic to get started. Try something like: \'Why Indian startups are struggling in 2026\'');
    return;
  }

  // If audience is blank, auto-infer from topic keywords
  if (!audience) {
    audience = inferAudience(topic);
    document.getElementById('audienceInput').value = audience;
  }

  _lastTopic = topic; // save before form gets cleared

  const btn = document.getElementById('generateBtn');
  btn.disabled = true;
  document.getElementById('btnText').textContent = 'Generating...';

  hide('formSection');
  show('progressSection');
  startElapsedTimer();

  // Clear only step timers — not the elapsed timer
  progressTimers.forEach(clearTimeout);
  progressTimers = [];
  // Step timings spread across ~420s (7 min) to match actual pipeline duration
  const stepTimings = [0, 8000, 20000, 45000, 70000, 120000, 200000, 300000, 370000];
  stepTimings.forEach((delay, i) => {
    progressTimers.push(setTimeout(() => {
      if (i > 0) setStep(i, 'done');
      setStep(i + 1, 'active');
    }, delay));
  });

  // Keep-alive ping — prevents browser/proxy from killing an idle connection
  // while Render is working. Pings the health endpoint every 30s.
  let keepAliveInterval;
  function startKeepAlive() {
    keepAliveInterval = setInterval(() => {
      fetch(`${API_URL}/docs`).catch(() => {});
    }, 30000);
  }
  function stopKeepAlive() {
    clearInterval(keepAliveInterval);
  }

  let timeout;
  try {
    const controller = new AbortController();
    timeout = setTimeout(() => controller.abort(), 480000); // 8 min timeout — pipeline takes ~400s

    startKeepAlive();

    const response = await fetch(`${API_URL}/generate-blog`, {
      method: 'POST',
      headers: { 'Content-Type': 'application/json' },
      body: JSON.stringify({ topic, audience: audience || 'general readers', length: selectedLength }),
      signal: controller.signal
    });

    clearTimeout(timeout);
    stopKeepAlive();
    clearProgressTimers();

    if (!response.ok) {
      const errData = await response.json().catch(() => ({}));
      const detail = errData.detail;
      // REVIEW decision — API wants clarification, not a hard error
      if (detail && typeof detail === 'object' && detail.status === 'review') {
        clearProgressTimers();
        hide('progressSection');
        show('formSection');
        btn.disabled = false;
        document.getElementById('btnText').textContent = 'Generate Blog';
        showFieldReview(detail.field || 'topic', detail.message || 'Could you clarify your input?');
        return;
      }
      const errMsg = (typeof detail === 'string' ? detail : detail?.message) || 'Something went wrong. Please try again.';
      throw new Error(errMsg);
    }
    const data = await response.json();

    for (let i = 1; i <= 9; i++) setStep(i, 'done');

    setTimeout(() => {
      hide('progressSection');
      renderOutput(data);
      show('outputSection');
    }, 800);

  } catch (err) {
    clearTimeout(timeout);
    stopKeepAlive();
    clearProgressTimers();
    hide('progressSection');
    show('formSection');
    btn.disabled = false;
    document.getElementById('btnText').textContent = 'Generate Blog';
    if (err.name === 'AbortError') {
      showFieldError('topic', 'Request timed out. The blog may still be generating on the server — please wait 30 seconds and try again.');
    } else {
      showFieldError('topic', err.message || 'Something went wrong. Please try again.');
    }
  }
}

function renderOutput(data) {
  renderScore(data.scores);
  renderBlog(data);
}

function renderScore(scores) {
  const overall = parseFloat(scores['Overall Score']) || 0;

  // Support both new human rubric keys and old keys as fallback
  const dims = [
    { keys: ['Does it feel human', 'Readability'],           label: 'Human' },
    { keys: ['Opening strength', 'Hook Strength'],           label: 'Hook'  },
    { keys: ['One original idea', 'Content Depth'],          label: 'Idea'  },
    { keys: ['Ending quality', 'Conclusion Quality'],        label: 'End'   },
    { keys: ['Would you share it', 'SEO Strength'],          label: 'Share' },
  ];

  // For each dimension find the first key that exists in scores
  const barsHtml = dims.map(d => {
    let raw = '';
    for (const k of d.keys) {
      const found = Object.keys(scores).find(sk => sk.toLowerCase().startsWith(k.toLowerCase()));
      if (found) { raw = scores[found]; break; }
    }
    // Extract leading number from strings like "8/10 — reason" or "8"
    const val = parseFloat((raw.match(/^(\d+(?:\.\d+)?)/) || [])[1]) || 0;
    const pct = (val / 10) * 100;
    return `
      <div class="score-bar-item">
        <div class="score-bar-track">
          <div class="score-bar-fill" style="height:${pct}%"></div>
        </div>
        <span class="score-bar-label">${d.label}</span>
      </div>`;
  }).join('');

  // Verdict: prefer 'Verdict', fall back to any key containing 'verdict'
  const verdictKey = Object.keys(scores).find(k => k.toLowerCase().includes('verdict')) || 'Verdict';
  const verdict = scores[verdictKey] || '';

  document.getElementById('scoreCard').innerHTML = `
    <div class="score-overall">
      <span class="score-number">${overall}</span>
      <span class="score-denom">/10</span>
    </div>
    <p class="score-verdict">${verdict}</p>
    <div class="score-bars">${barsHtml}</div>
  `;
}

async function fetchUnsplashImage(query) {
  try {
    const res = await fetch(`https://source.unsplash.com/800x400/?${encodeURIComponent(query)}`);
    return res.url;
  } catch {
    return null;
  }
}

function cleanMarkdown(text) {
  return text
    .replace(/\*\*(.*?)\*\*/g, '$1')
    .replace(/\*(.*?)\*/g, '$1')
    .replace(/^#+\s/gm, '')
    .trim();
}

// Render inline markdown: **bold**, *italic*, [text](url)
function renderInline(text) {
  return text
    .replace(/\*\*(.*?)\*\*/g, '<strong>$1</strong>')
    .replace(/\*(.*?)\*/g, '<em>$1</em>')
    .replace(/\[([^\]]+)\]\(([^)]+)\)/g, '<a href="$2" target="_blank" rel="noopener">$1</a>');
}

async function renderBlog(data) {
  const { topic, final_blog, extras, seo } = data;

  // TL;DR
  const tldrItems = (extras.tldr || []).map(b => `<li>${b}</li>`).join('');
  const tldrHtml = tldrItems ? `
    <div class="blog-tldr">
      <div class="blog-tldr-title">TL;DR</div>
      <ul>${tldrItems}</ul>
    </div>` : '';

  // Meta
  const readTime = seo['Estimated Read Time'] || '';
  const metaHtml = `
    <div class="blog-meta">
      ${readTime ? `<span class="blog-meta-item">${readTime}</span>` : ''}
      <span class="blog-meta-item">${data.length || 'medium'}</span>
      <span class="blog-meta-item">AI Generated</span>
    </div>`;

  // Parse blog into sections and inject images
  const lines = final_blog.split('\n');
  let bodyHtml = '';
  let imageCount = 0;
  const maxImages = data.length === 'long' ? 3 : data.length === 'medium' ? 2 : 1;
  const imageKeywords = topic.split(' ').slice(0, 3).join(' ');
  let h2Count = 0;
  let chapterCount = 0;
  let inSources = false;
  let sourcesHtml = '';
  let bodyLineCount = 0; // track how many body lines we've seen before allowing Sources detection

  for (let i = 0; i < lines.length; i++) {
    const raw = lines[i];
    const line = raw.trim();
    if (!line) continue;

    // Detect Sources section — only after substantial body content (10+ lines)
    // Handles: "Sources", "## Sources", "### Sources", "**Sources**", "Sources:"
    if (
      bodyLineCount >= 10 &&
      (
        /^sources\s*$/i.test(line) ||
        /^#{1,3}\s*sources\s*$/i.test(line) ||
        /^\*\*sources\*\*\s*$/i.test(line) ||
        /^sources\s*:\s*$/i.test(line)
      )
    ) {
      inSources = true;
      continue;
    }

    if (inSources) {
      // Parse: [1] Source name — URL  or  [1] Source name
      const citMatch = line.match(/^\[(\d+)\]\s+(.+)/);
      if (citMatch) {
        const num  = citMatch[1];
        const rest = citMatch[2].trim();
        // Match trailing " — https://..." or " - https://..."
        const urlMatch = rest.match(/^(.+?)\s+[—\-]+\s+(https?:\/\/\S+)$/);
        if (urlMatch) {
          const name = urlMatch[1].trim();
          const url  = urlMatch[2].trim();
          sourcesHtml += `<li><span class="src-num">[${num}]</span> <a href="${url}" target="_blank" rel="noopener">${name}</a></li>`;
        } else {
          const clean = rest.replace(/\s+[—\-]+\s*$/, '').trim();
          if (clean.startsWith('http')) {
            sourcesHtml += `<li><span class="src-num">[${num}]</span> <a href="${clean}" target="_blank" rel="noopener">${clean}</a></li>`;
          } else {
            const searchUrl = `https://www.google.com/search?q=${encodeURIComponent(clean)}`;
            sourcesHtml += `<li><span class="src-num">[${num}]</span> <a href="${searchUrl}" target="_blank" rel="noopener">${clean}</a></li>`;
          }
        }
      } else if (line.startsWith('http')) {
        // Bare URL line — make it clickable
        sourcesHtml += `<li><a href="${line}" target="_blank" rel="noopener">${line}</a></li>`;
      } else if (line.match(/^[—\-]\s+/)) {
        // LLM used "— text" bullet format inside sources
        const text = line.replace(/^[—\-]\s+/, '').trim();
        const searchUrl = `https://www.google.com/search?q=${encodeURIComponent(text)}`;
        sourcesHtml += `<li><a href="${searchUrl}" target="_blank" rel="noopener">${text}</a></li>`;
      }
      // Silently skip lines that don't match any pattern (stray punctuation, blank-looking lines)
      continue;
    }

    // --- Explicit markdown heading detection ---
    const h3Match = line.match(/^###\s+(.+)/);
    const h2Match = !h3Match && line.match(/^##\s+(.+)/);
    const h1Match = !h3Match && !h2Match && line.match(/^#\s+(.+)/);

    if (h3Match) {
      chapterCount++;
      bodyLineCount++;
      const chapterNum = String(chapterCount).padStart(2, '0');
      bodyHtml += `
        <div class="blog-chapter">
          <span class="blog-chapter-label">Chapter ${chapterNum}</span>
          <h3 class="blog-subsection-heading">${renderInline(h3Match[1])}</h3>
        </div>`;
    } else if (h2Match) {
      h2Count++;
      bodyLineCount++;
      bodyHtml += `<h2 class="blog-section-heading">${renderInline(h2Match[1])}</h2>`;
      // Images disabled for now — will re-enable with a proper image API in future
      // if (imageCount < maxImages && h2Count % 2 === 0) {
      //   const imgUrl = `https://source.unsplash.com/800x400/?${encodeURIComponent(imageKeywords)}&sig=${imageCount}`;
      //   bodyHtml += `<img src="${imgUrl}" alt="${topic}" class="blog-image" loading="lazy" />`;
      //   imageCount++;
      // }
    } else if (h1Match) {
      h2Count++;
      bodyLineCount++;
      bodyHtml += `<h2 class="blog-section-heading">${renderInline(h1Match[1])}</h2>`;
    } else if (line.startsWith('---') || line.startsWith('***')) {
      continue;
    } else {
      bodyLineCount++;
      bodyHtml += `<p>${renderInline(line)}</p>`;
    }
  }

  // Build sources block if any citations were found
  const sourcesBlock = sourcesHtml ? `
    <div class="blog-sources">
      <div class="blog-sources-title">Sources</div>
      <ol class="blog-sources-list">${sourcesHtml}</ol>
    </div>` : '';

  // Pull quote
  const pullQuoteHtml = extras.pull_quote ? `
    <blockquote class="blog-pull-quote">"${cleanMarkdown(extras.pull_quote)}"</blockquote>` : '';

  // Key takeaway
  const takeawayHtml = extras.key_takeaway ? `
    <div class="blog-key-takeaway">
      <div class="blog-key-takeaway-label">Key Takeaway</div>
      <p>${cleanMarkdown(extras.key_takeaway)}</p>
    </div>` : '';

  // SEO section
  const seoHtml = `
    <div class="seo-section">
      <div class="seo-title">SEO Metadata</div>
      <div class="seo-grid">
        <div class="seo-item"><label>Meta Title</label><p>${seo['Meta Title'] || ''}</p></div>
        <div class="seo-item"><label>Focus Keyword</label><p>${seo['Focus Keyword'] || ''}</p></div>
        <div class="seo-item"><label>Meta Description</label><p>${seo['Meta Description'] || ''}</p></div>
        <div class="seo-item"><label>Read Time</label><p>${seo['Estimated Read Time'] || ''}</p></div>
      </div>
    </div>`;

  document.getElementById('blogContent').innerHTML = `
    ${tldrHtml}
    ${metaHtml}
    <h1 class="blog-title">${topic}</h1>
    <div class="blog-body">${bodyHtml}</div>
    ${sourcesBlock}
    ${pullQuoteHtml}
    ${takeawayHtml}
    ${seoHtml}
  `;

  // Ensure all links in sources open in a new tab when clicked
  document.querySelectorAll('.blog-sources-list a').forEach(link => {
    link.addEventListener('click', e => {
      e.preventDefault();
      window.open(link.getAttribute('href'), '_blank', 'noopener');
    });
  });
}

function downloadPDF() {
  const topic = _lastTopic || document.getElementById('topicInput').value.trim() || 'blog';
  const filename = topic.replace(/[^a-z0-9]/gi, '_').toLowerCase().slice(0, 50) + '.pdf';
  const element = document.getElementById('blogContent');

  // Inject dark-theme styles + hide images (broken Unsplash URLs)
  const styleTag = document.createElement('style');
  styleTag.id = 'pdf-dark-styles';
  styleTag.textContent = `
    .blog-article, #blogContent { background: #111111 !important; color: #f0ece4 !important; }
    .blog-title { color: #f0ece4 !important; }
    .blog-section-heading { color: #f0ece4 !important; }
    .blog-chapter-label { color: #c9a96e !important; }
    .blog-subsection-heading { color: #f0ece4 !important; }
    .blog-body { color: #d4cfc7 !important; }
    .blog-body p { color: #d4cfc7 !important; }
    .blog-tldr { background: #1a1a1a !important; border-left: 3px solid #c9a96e !important; }
    .blog-tldr-title { color: #c9a96e !important; }
    .blog-tldr li { color: #888880 !important; }
    .blog-meta-item { color: #555550 !important; background: #1a1a1a !important; border: 1px solid #333 !important; }
    .blog-pull-quote { color: #e8d5b0 !important; border-left: 3px solid #c9a96e !important; }
    .blog-key-takeaway { background: #1a1a1a !important; border: 1px solid rgba(201,169,110,0.3) !important; }
    .blog-key-takeaway-label { color: #c9a96e !important; }
    .blog-key-takeaway p { color: #f0ece4 !important; }
    .seo-section { background: #1a1a1a !important; border: 1px solid #333 !important; }
    .seo-title { color: #555550 !important; }
    .seo-item label { color: #555550 !important; }
    .seo-item p { color: #888880 !important; }
    .blog-sources { border-top: 1px solid #333 !important; }
    .blog-sources-title { color: #555550 !important; }
    .blog-sources-list li { color: #555550 !important; }
    .blog-image { display: none !important; }
  `;
  document.head.appendChild(styleTag);

  const PDF_W_MM   = 210;
  const PDF_H_MM   = 297;
  const MARGIN_MM  = 14;
  const SCALE      = 2;
  const MM_TO_PX   = 3.7795275591;

  // Reserve 6mm at the bottom for page numbers
  const PAGE_NUM_H_MM = 6;
  const contentH_mm   = PDF_H_MM - MARGIN_MM * 2 - PAGE_NUM_H_MM;
  const contentH_px   = contentH_mm * MM_TO_PX * SCALE;
  const imgW_mm       = PDF_W_MM - MARGIN_MM * 2;

  // Collect the top-offsets (relative to blogContent) of every element
  // we must NOT split across: chapter blocks, pull quotes, key takeaway, tldr
  const avoidBreakEls = element.querySelectorAll(
    '.blog-chapter, .blog-pull-quote, .blog-key-takeaway, .blog-tldr, .seo-section, .blog-sources'
  );
  const elementRect = element.getBoundingClientRect();

  // Build a sorted list of "avoid-break" top positions in canvas px
  const avoidTops = Array.from(avoidBreakEls).map(el => {
    const r = el.getBoundingClientRect();
    return (r.top - elementRect.top + window.scrollY) * SCALE;
  }).sort((a, b) => a - b);

  // Build paragraph break positions — bottom edge of every <p> in the blog body
  // Used to avoid cutting mid-paragraph
  const paraBreaks = Array.from(element.querySelectorAll('.blog-body p')).map(p => {
    const r = p.getBoundingClientRect();
    return (r.bottom - elementRect.top + window.scrollY) * SCALE;
  }).sort((a, b) => a - b);

  // Collect source links BEFORE html2canvas (positions are stable at this point)
  const sourceLinks = [];
  document.querySelectorAll('.blog-sources-list a[href]').forEach(a => {
    const r = a.getBoundingClientRect();
    sourceLinks.push({
      url:  a.getAttribute('href'),
      top:  (r.top  - elementRect.top  + window.scrollY) * SCALE,
      left: (r.left - elementRect.left) * SCALE,
      w:    r.width  * SCALE,
      h:    r.height * SCALE,
    });
  });

  html2canvas(element, {
    scale: SCALE,
    backgroundColor: '#111111',
    useCORS: true,
    logging: false,
    scrollX: 0,
    scrollY: -window.scrollY,
    windowWidth: document.documentElement.scrollWidth
  }).then(canvas => {
    const imgW_px    = canvas.width;
    const totalH_px  = canvas.height;
    const pxToMm     = imgW_mm / imgW_px;

    const { jsPDF } = window.jspdf;
    const pdf = new jsPDF({ unit: 'mm', format: 'a4', orientation: 'portrait' });

    // Content-aware page splitting:
    // For each proposed slice boundary, check if it would cut through
    // an avoid-break element. If yes, move the boundary up to just
    // before that element's top so it starts fresh on the next page.
    function smartSplitY(currentY) {
      const proposed = currentY + contentH_px;
      if (proposed >= totalH_px) return totalH_px; // last page

      // Look for any avoid-break element that starts within 120px of
      // the proposed cut line — nudge the cut up to just before it
      const LOOKAHEAD = 120 * SCALE;
      for (const top of avoidTops) {
        if (top > proposed - LOOKAHEAD && top < proposed + LOOKAHEAD) {
          return Math.max(currentY + 1, top - 4);
        }
      }

      // Also avoid cutting mid-paragraph — scan back up to 60px to find
      // the nearest paragraph boundary (approximated as a gap in content)
      const PARA_SCAN = 60 * SCALE;
      for (const top of paraBreaks) {
        if (top <= proposed && top >= proposed - PARA_SCAN) {
          return Math.max(currentY + 1, top);
        }
      }

      return proposed;
    }

    let yOffset  = 0;
    let pageNum  = 0;

    while (yOffset < totalH_px) {
      const nextY   = smartSplitY(yOffset);
      const sliceH  = nextY - yOffset;

      const pageCanvas     = document.createElement('canvas');
      pageCanvas.width     = imgW_px;
      pageCanvas.height    = sliceH;
      pageCanvas.getContext('2d').drawImage(
        canvas, 0, yOffset, imgW_px, sliceH, 0, 0, imgW_px, sliceH
      );

      const imgData   = pageCanvas.toDataURL('image/jpeg', 0.97);
      const sliceH_mm = sliceH * pxToMm;

      if (pageNum > 0) pdf.addPage();

      pdf.addImage(imgData, 'JPEG', MARGIN_MM, MARGIN_MM, imgW_mm, sliceH_mm);

      // Page number — bottom center
      pageNum++;
      pdf.setFontSize(9);
      pdf.setTextColor(120, 110, 100);
      pdf.text(
        String(pageNum),
        PDF_W_MM / 2,
        PDF_H_MM - MARGIN_MM + 2,
        { align: 'center' }
      );

      yOffset = nextY;
    }

    // Overlay invisible clickable link annotations on top of source links.
    // We know each link's canvas-pixel position; convert to the correct
    // page + mm offset and call pdf.link() which adds a hotspot without
    // touching the image underneath.
    if (sourceLinks.length > 0) {
      // Rebuild page boundaries so we know which page each link lands on
      const pageBoundaries = [];
      let scanY = 0;
      while (scanY < totalH_px) {
        const endY = smartSplitY(scanY);
        pageBoundaries.push({ start: scanY, end: endY });
        scanY = endY;
      }

      sourceLinks.forEach(link => {
        // Find which page this link's top falls on
        for (let p = 0; p < pageBoundaries.length; p++) {
          const { start, end } = pageBoundaries[p];
          if (link.top >= start && link.top < end) {
            // Convert canvas-px coords to mm on this page
            const xMm = link.left  * pxToMm + MARGIN_MM;
            const yMm = (link.top - start) * pxToMm + MARGIN_MM;
            const wMm = link.w * pxToMm;
            const hMm = link.h * pxToMm;

            pdf.setPage(p + 1);
            pdf.link(xMm, yMm, wMm, hMm, { url: link.url });
            break;
          }
        }
      });
    }

    pdf.save(filename);
    const tag = document.getElementById('pdf-dark-styles');
    if (tag) tag.remove();
  });
}
