import React, { useRef, useState } from "react";
import { createRoot } from "react-dom/client";
import {
  AlertTriangle,
  ArrowUpRight,
  BadgeCheck,
  BookOpenText,
  Building2,
  CalendarDays,
  ChevronDown,
  CircleCheck,
  Clock3,
  Database,
  FileText,
  GitBranch,
  Info,
  Menu,
  PanelLeft,
  Plus,
  Search,
  Send,
  ShieldCheck,
  Upload,
  UserRound,
  X,
} from "lucide-react";
import "./styles.css";

const CONTRACT_TEXT = `MASTER SERVICES AGREEMENT

This Master Services Agreement ("Agreement") is entered into by and between Acme Corporation Pty Ltd ("Acme") and Globex Pty Ltd ("Service Provider").

INDEMNIFICATION
The Client agrees to indemnify and hold the Service Provider harmless from any claims, damages, or liabilities arising out of the Client's use of the services.

CONFIDENTIALITY
The parties agree to maintain the confidentiality of all proprietary information.

TERM AND TERMINATION
This Agreement commences on 1 July 2026 and continues for a period of 12 months. Either party may terminate for convenience by providing 60 days' written notice.

PAYMENT
The total fees for the Services under this Agreement shall be AUD 250,000.

GOVERNING LAW
This Agreement is governed by the laws of New South Wales, Australia.`;

const QUESTIONS = [
  "What is the termination notice period?",
  "Can the agreement be terminated early?",
  "What happens if either party breaches?",
  "Which clauses impose confidentiality obligations?",
  "Which clauses relate to indemnification?",
];
const PROCUREMENT_QUESTIONS = [
  "Which buyers have the highest total tender value, grouped by currency?",
  "Which suppliers received the most awards?",
  "How many releases are there by procurement method?",
];
const HISTORY_QUESTIONS = [
  "What changed in the termination terms?",
  "Which version has the latest effective terms?",
  "Which obligations changed between versions?",
];
const API_UNAVAILABLE =
  "Cannot reach the ContractGraph API. Start it from the project folder with: uv run uvicorn contractgraph.server:app --reload --port 8000";

const ANSWERS = {
  "What is the termination notice period?": {
    answer: "Either party must provide 60 days' written notice to terminate for convenience.",
    confidence: "High confidence",
    citation: "Page 1 · Section 5",
    passages: [
      {
        title: "Term and Termination",
        text: "Either party may terminate for convenience by providing 60 days' written notice.",
        page: "Page 1",
        section: "Section 5",
      },
    ],
  },
  "Can the agreement be terminated early?": {
    answer: "Yes. Either party may terminate for convenience during the 12-month term, subject to 60 days' written notice.",
    confidence: "High confidence",
    citation: "Page 1 · Section 5",
    passages: [
      {
        title: "Term and Termination",
        text: "This Agreement commences on 1 July 2026 and continues for a period of 12 months.",
        page: "Page 1",
        section: "Section 5",
      },
      {
        title: "Termination Right",
        text: "Either party may terminate for convenience by providing 60 days' written notice.",
        page: "Page 1",
        section: "Section 5",
      },
    ],
  },
};

async function readApiResponse(response, action) {
  const body = await response.text();
  let payload;
  try {
    payload = body ? JSON.parse(body) : {};
  } catch {
    if (!response.ok) {
      throw new Error(body || `${action} failed (${response.status})`);
    }
    throw new Error(`The ${action.toLowerCase()} API returned an invalid response.`);
  }
  if (!response.ok) {
    throw new Error(payload.detail || `${action} failed (${response.status})`);
  }
  return payload;
}

function App() {
  const [contractName, setContractName] = useState("Master Services Agreement");
  const [contractText, setContractText] = useState(CONTRACT_TEXT);
  const [question, setQuestion] = useState(QUESTIONS[0]);
  const [customQuestion, setCustomQuestion] = useState("");
  const [answer, setAnswer] = useState(ANSWERS[QUESTIONS[0]]);
  const [searching, setSearching] = useState(false);
  const [activeSection, setActiveSection] = useState("Indemnification Clause");
  const [mobileChat, setMobileChat] = useState(false);
  const [uploadError, setUploadError] = useState("");
  const [uploadedContract, setUploadedContract] = useState(false);
  const [procurementDataset, setProcurementDataset] = useState(null);
  const [revisions, setRevisions] = useState([]);
  const fileRef = useRef(null);
  const datasetFileRef = useRef(null);
  const revisionsFileRef = useRef(null);
  const requestIdRef = useRef(0);
  const suggestedQuestions = procurementDataset
    ? PROCUREMENT_QUESTIONS
    : revisions.length >= 2 ? HISTORY_QUESTIONS : QUESTIONS;

  const askQuestion = (value) => {
    const selected = value || customQuestion.trim();
    if (!selected) return;
    if (revisions.length >= 2 && revisions.some((item) => !item.effective_date)) {
      setUploadError("Add an effective date for every document before comparing versions.");
      return;
    }
    const requestId = ++requestIdRef.current;
    setQuestion(selected);
    setMobileChat(true);
    setSearching(true);
    const reviewingHistory = revisions.length >= 2 && !procurementDataset;
    fetch(procurementDataset ? "/api/dataset/ask" : reviewingHistory ? "/api/review/history" : "/api/review", {
      method: "POST",
      headers: { "Content-Type": "application/json" },
      body: JSON.stringify(procurementDataset
        ? { question: selected }
        : reviewingHistory
        ? { question: selected, documents: revisions }
        : {
            contract_name: contractName,
            contract_text: contractText,
            question: selected,
          }),
    })
      .then((response) => readApiResponse(response, "Review"))
      .then((payload) => {
        if (requestId !== requestIdRef.current) return;
        if (reviewingHistory) {
          const changes = payload.changes || [];
          setAnswer({
            answer: payload.answer,
            confidence: "Version comparison",
            citation: `${changes.length} cited finding${changes.length === 1 ? "" : "s"}`,
            claims: changes,
            passages: (payload.evidence || []).slice(0, 8).map((item, index) => ({
              title: `Evidence ${item.index || index + 1}`,
              text: item.text,
              page: "Dated document",
              section: item.kind || "Clause",
            })),
            graphPath: payload.graph_path || [],
          });
          return;
        }
        if (procurementDataset) {
          const citedRows = payload.citations?.length
            ? payload.citations
            : (payload.rows || []).map((_, index) => index + 1);
          setAnswer({
            answer: payload.summary,
            confidence: "Dataset analysis",
            citation: `${citedRows.length} cited result row${citedRows.length === 1 ? "" : "s"}`,
            passages: citedRows.map((number) => ({
              title: `Result ${number}`,
              text: JSON.stringify(payload.rows[number - 1]),
              page: "Query result",
              section: "Cited row",
            })),
            sql: payload.sql,
            graphPath: [],
          });
          return;
        }
        const spans = payload.answers || [];
        setAnswer({
          answer: spans.length
            ? spans.map((span) => span.text).join(" ")
            : "No supporting clause was found.",
          confidence: spans.length ? "Graph-backed answer" : "No evidence found",
          citation: `${spans.length} cited span${spans.length === 1 ? "" : "s"}`,
          passages: (payload.evidence || []).slice(0, 5).map((item, index) => ({
            title: `Evidence ${index + 1}`,
            text: item.text,
            page: "Contract text",
            section: item.kind || "Clause",
          })),
          graphPath: payload.graph_path || [],
        });
      })
      .catch((error) => {
        if (requestId !== requestIdRef.current) return;
        const apiUnavailable = error instanceof TypeError;
        setAnswer({
          answer: apiUnavailable ? API_UNAVAILABLE : error.message,
          confidence: apiUnavailable ? "Backend unavailable" : "Request failed",
          citation: "Check API setup",
          passages: [],
          graphPath: [],
        });
      })
      .finally(() => {
        if (requestId === requestIdRef.current) setSearching(false);
      });
  };

  const uploadDataset = (event) => {
    const file = event.target.files?.[0];
    if (!file) return;
    requestIdRef.current += 1;
    setSearching(false);
    if (!file.name.toLowerCase().endsWith(".tar.gz") && !file.name.toLowerCase().endsWith(".tgz")) {
      setUploadError("Please upload a .tar.gz or .tgz procurement dataset archive.");
      event.target.value = "";
      return;
    }
    setUploadError("");
    const form = new FormData();
    form.append("file", file);
    fetch("/api/dataset/upload", { method: "POST", body: form })
      .then((response) => readApiResponse(response, "Dataset upload"))
      .then((payload) => {
        setRevisions([]);
        setProcurementDataset(payload);
        setContractName("Uganda procurement dataset");
        setContractText("");
        setQuestion(PROCUREMENT_QUESTIONS[0]);
        setAnswer({
          answer: "Ask a question to summarize or compare procurement records.",
          confidence: "Dataset ready",
          citation: `${payload.total_records.toLocaleString()} records`,
          passages: [],
          graphPath: [],
        });
      })
      .catch((error) => setUploadError(
        error instanceof TypeError ? API_UNAVAILABLE : error.message
      ))
      .finally(() => { event.target.value = ""; });
  };

  const uploadContract = (event) => {
    const file = event.target.files?.[0];
    if (!file) return;
    requestIdRef.current += 1;
    setSearching(false);
    const extension = file.name.split(".").pop()?.toLowerCase();
    if (!["txt", "md", "pdf", "doc", "docx"].includes(extension)) {
      setUploadError("Please upload a .txt, .md, .pdf, .doc, or .docx file.");
      event.target.value = "";
      return;
    }
    setUploadError("");
    if (["pdf", "doc", "docx"].includes(extension)) {
      const form = new FormData();
      form.append("file", file);
      fetch("/api/upload", { method: "POST", body: form })
        .then((response) => readApiResponse(response, "Upload"))
        .then((payload) => {
          setRevisions([]);
          setProcurementDataset(null);
          setContractName(payload.contract_name);
          setContractText(payload.contract_text);
          setUploadedContract(true);
        })
        .catch((error) => setUploadError(
          error instanceof TypeError ? API_UNAVAILABLE : error.message
        ))
        .finally(() => { event.target.value = ""; });
      return;
    }
    file.text()
      .then((text) => {
        if (!text.trim()) {
          setUploadError("The selected file is empty.");
          return;
        }
        setProcurementDataset(null);
        setRevisions([]);
        setContractName(file.name.replace(/\.[^.]+$/, ""));
        setContractText(text);
        setUploadedContract(true);
      })
      .catch(() => setUploadError("The selected file could not be read."));
    event.target.value = "";
  };

  const uploadRevisions = async (event) => {
    const files = Array.from(event.target.files || []);
    if (!files.length) return;
    requestIdRef.current += 1;
    setSearching(false);
    if (revisions.length + files.length > 12) {
      setUploadError("A history can contain at most 12 documents.");
      event.target.value = "";
      return;
    }
    setUploadError("");
    try {
      const loaded = await Promise.all(files.map(async (file) => {
        const extension = file.name.split(".").pop()?.toLowerCase();
        if (!["txt", "md", "pdf", "doc", "docx"].includes(extension)) {
          throw new Error("History documents must be .txt, .md, .pdf, .doc, or .docx files.");
        }
        let text;
        if (["pdf", "doc", "docx"].includes(extension)) {
          const form = new FormData();
          form.append("file", file);
          const response = await fetch("/api/upload", { method: "POST", body: form });
          const payload = await readApiResponse(response, "Upload");
          text = payload.contract_text;
        } else {
          text = await file.text();
        }
        if (!text.trim()) throw new Error(`${file.name} contains no readable text.`);
        return {
          name: file.name,
          effective_date: "",
          text,
        };
      }));
      setProcurementDataset(null);
      setRevisions((current) => [...current, ...loaded]);
      setContractName("Contract history");
      setContractText("");
      setUploadedContract(true);
      setQuestion("What changed in these dated versions?");
      setAnswer({
        answer: "Add each document’s effective date, then ask what changed.",
        confidence: "History ready",
        citation: `${revisions.length + loaded.length} documents`,
        passages: [],
        graphPath: [],
      });
    } catch (error) {
      setUploadError(error instanceof TypeError ? API_UNAVAILABLE : error.message);
    } finally {
      event.target.value = "";
    }
  };

  return (
    <main className="app-shell">
      <aside className="rail">
        <button className="icon-button rail-logo" aria-label="ContractGraph home">
          <GitBranch size={21} />
        </button>
        <nav>
          <button className="icon-button rail-active" title="Documents" aria-label="Documents">
            <FileText size={19} />
          </button>
          <button className="icon-button" title="Knowledge graph" aria-label="Knowledge graph">
            <GitBranch size={19} />
          </button>
          <button className="icon-button" title="Search" aria-label="Search">
            <Search size={19} />
          </button>
        </nav>
        <button className="icon-button rail-avatar" aria-label="Account">
          <UserRound size={18} />
        </button>
      </aside>

      <section className="workspace">
        <header className="topbar">
          <div className="brand">
            <button className="icon-button menu-button" aria-label="Menu">
              <Menu size={19} />
            </button>
            <span className="brand-mark"><GitBranch size={17} /></span>
            <strong>ContractGraph</strong>
            <span className="beta">AI</span>
          </div>
          <div className="top-actions">
            <button className="benchmark-button">
              <CircleCheck size={15} /> CUAD benchmark
            </button>
            <button className="upload-button" onClick={() => fileRef.current?.click()}>
              <Upload size={16} /> Upload contract
            </button>
            <button className="dataset-upload-button" onClick={() => revisionsFileRef.current?.click()}>
              <GitBranch size={16} /> Add revisions
            </button>
            <button className="dataset-upload-button" onClick={() => datasetFileRef.current?.click()}>
              <Database size={16} /> Upload dataset
            </button>
            <input ref={fileRef} type="file" accept=".txt,.md,.pdf,.doc,.docx,text/plain,text/markdown,application/pdf,application/msword,application/vnd.openxmlformats-officedocument.wordprocessingml.document" hidden onChange={uploadContract} />
            <input ref={revisionsFileRef} type="file" multiple accept=".txt,.md,.pdf,.doc,.docx,text/plain,text/markdown,application/pdf,application/msword,application/vnd.openxmlformats-officedocument.wordprocessingml.document" hidden onChange={uploadRevisions} />
            <input ref={datasetFileRef} type="file" accept=".tar.gz,.tgz,application/gzip" hidden onChange={uploadDataset} />
            <button className="icon-button" aria-label="More options">
              <ChevronDown size={17} />
            </button>
          </div>
        </header>

        <div className="document-layout">
          <section className="document-panel">
            <div className="document-heading">
              <div>
                <span className="eyebrow">{procurementDataset ? "PROCUREMENT DATASET" : "COMMERCIAL AGREEMENT"}</span>
                <h1>{contractName}</h1>
              </div>
              <span className="status-pill"><BadgeCheck size={14} /> {procurementDataset ? `${procurementDataset.total_records.toLocaleString()} records` : uploadedContract ? "Loaded" : "Indexed"}</span>
            </div>

            <div className="document-toolbar">
              <button className="icon-button"><PanelLeft size={17} /></button>
              <span>{procurementDataset ? "Dataset overview" : "Page 1 of 1"}</span>
              <button className="text-button">More <ChevronDown size={14} /></button>
            </div>

            <article className="contract-page">
              {uploadError && <p className="upload-error" role="alert">{uploadError}</p>}
              {revisions.length ? (
                <div className="revision-overview">
                  <p className="contract-title">DATED DOCUMENT HISTORY</p>
                  <p>Documents are indexed together in one graph. Set each effective date to compare the versions in order.</p>
                  <ol>
                    {revisions.map((revision, index) => (
                      <li key={`${revision.name}-${index}`}>
                        <div><strong>{revision.name}</strong><span>{revision.text.length.toLocaleString()} characters</span></div>
                        <label>
                          <span>Effective date</span>
                          <input
                            type="date"
                            value={revision.effective_date}
                            onChange={(event) => setRevisions((current) => current.map((item, itemIndex) => (
                              itemIndex === index ? { ...item, effective_date: event.target.value } : item
                            )))}
                          />
                        </label>
                      </li>
                    ))}
                  </ol>
                </div>
              ) : procurementDataset ? (
                <div className="dataset-overview">
                  <p className="contract-title">PROCUREMENT DATASET</p>
                  <p>Records loaded for cross-table summaries and comparisons:</p>
                  <ul>
                    {Object.entries(procurementDataset.table_counts).map(([table, count]) => (
                      <li key={table}><strong>{table}</strong><span>{count.toLocaleString()} rows</span></li>
                    ))}
                  </ul>
                </div>
              ) : uploadedContract ? (
                <>
                  <p className="contract-title">{contractName.toUpperCase()}</p>
                  <pre className="uploaded-contract">{contractText}</pre>
                </>
              ) : (
              <>
              <p className="contract-title">MASTER SERVICES AGREEMENT</p>
              <p>This Master Services Agreement ("Agreement") is entered into by and between:</p>
              <div className="party-grid">
                <div><strong>Acme Corporation Pty Ltd</strong><span>123 Queen Street, Brisbane</span></div>
                <div><strong>Globex Pty Ltd</strong><span>456 George Street, Sydney</span></div>
              </div>

              <section
                className={activeSection === "Indemnification Clause" ? "clause highlighted" : "clause"}
                onClick={() => setActiveSection("Indemnification Clause")}
              >
                <h3>Indemnification Clause</h3>
                <p>The Client agrees to indemnify and hold the Service Provider harmless from any claims, damages, or liabilities arising out of the Client's use of the services.</p>
              </section>

              <section
                className={activeSection === "Confidentiality Clause" ? "clause highlighted blue" : "clause"}
                onClick={() => setActiveSection("Confidentiality Clause")}
              >
                <h3>Confidentiality Clause</h3>
                <p>The parties agree to maintain the confidentiality of all proprietary information.</p>
              </section>

              <section
                className={activeSection === "Term and Termination" ? "clause highlighted amber" : "clause"}
                onClick={() => setActiveSection("Term and Termination")}
              >
                <h3>Term and Termination</h3>
                <p>This Agreement commences on 1 July 2026 and continues for a period of 12 months. Either party may terminate for convenience by providing 60 days' written notice.</p>
              </section>

              <section className="clause">
                <h3>Payment</h3>
                <p>The total fees for the Services under this Agreement shall be AUD 250,000.</p>
              </section>
              </>
              )}
            </article>
          </section>

          <aside className={`inspector ${mobileChat ? "mobile-open" : ""}`}>
            <div className="inspector-header">
              <div>
                <span className="eyebrow">CONTRACT REVIEW</span>
                <h2>Ask ContractGraph</h2>
              </div>
              <button className="icon-button close-mobile" onClick={() => setMobileChat(false)} aria-label="Close">
                <X size={18} />
              </button>
            </div>

            <div className="question-list">
              {suggestedQuestions.map((item) => (
                <button
                  key={item}
                  className={question === item ? "question-chip active" : "question-chip"}
                  onClick={() => askQuestion(item)}
                >
                  {item}
                </button>
              ))}
            </div>

            <div className="answer-card">
              {searching ? (
                <div className="loading-state">
                  <div className="spinner" />
                  <div>
                    <strong>{procurementDataset ? "Analyzing procurement data" : "Tracing the relationship graph"}</strong>
                    <span>{procurementDataset ? "Querying records and preparing cited results..." : "Retrieving connected clauses and sources..."}</span>
                  </div>
                </div>
              ) : (
                <>
                  <div className="answer-meta">
                    <span className="confidence"><ShieldCheck size={14} /> {answer.confidence}</span>
                    <span>{answer.citation}</span>
                  </div>
                  <h3>{question}</h3>
                  <p className="answer-text">{answer.answer}</p>
                  {answer.claims?.length > 0 && (
                    <ul className="history-claims">
                      {answer.claims.map((claim, index) => (
                        <li key={`${claim.text}-${index}`}>
                          <span>{claim.text}</span>
                          <small>Sources {claim.citations.map((number) => `[${number}]`).join(" ")}</small>
                        </li>
                      ))}
                    </ul>
                  )}
                  {answer.sql && <pre className="query-sql">{answer.sql}</pre>}
                  <div className="source-divider"><span>SUPPORTING EVIDENCE</span></div>
                  <div className="evidence-list">
                    {answer.passages.map((passage, index) => (
                      <button className="evidence-card" key={passage.title}>
                        <div className="evidence-number">{index + 1}</div>
                        <div>
                          <strong>{passage.title}</strong>
                          <p>{!answer.sql && passage.text.length > 170 ? `${passage.text.slice(0, 170)}...` : passage.text}</p>
                          <span>{passage.page} · {passage.section}</span>
                        </div>
                        <ArrowUpRight size={15} />
                      </button>
                    ))}
                  </div>
                  <div className="path-card">
                    <div className="path-heading">
                      <GitBranch size={16} />
                      <strong>Relationship path</strong>
                    </div>
                    {answer.graphPath?.length ? (
                      <div className="path-flow">
                        {answer.graphPath.slice(0, 3).map((step, index) => (
                          <React.Fragment key={step}>
                            {index > 0 && <i />}
                            <span>{step}</span>
                          </React.Fragment>
                        ))}
                      </div>
                    ) : (
                      <div className="path-flow"><span>Relationship unavailable</span></div>
                    )}
                  </div>
                </>
              )}
            </div>

            <div className="composer">
              <input
                value={customQuestion}
                onChange={(event) => setCustomQuestion(event.target.value)}
                onKeyDown={(event) => event.key === "Enter" && askQuestion()}
                placeholder="Ask about this contract..."
              />
              <button onClick={() => askQuestion()} aria-label="Send question">
                <Send size={17} />
              </button>
            </div>
          </aside>
        </div>
      </section>
    </main>
  );
}

createRoot(document.getElementById("root")).render(
  <React.StrictMode>
    <App />
  </React.StrictMode>
);
