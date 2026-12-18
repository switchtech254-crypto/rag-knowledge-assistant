
"use client";

import {
  useCallback,
  useEffect,
  useRef,
  useState,
} from "react";
import ReactMarkdown from "react-markdown";
import remarkGfm from "remark-gfm";
import {
  BookOpen,
  Check,
  ChevronDown,
  Clock3,
  FileText,
  Menu,
  MessageSquare,
  MoreHorizontal,
  Plus,
  Send,
  ShieldCheck,
  Sparkles,
  Trash2,
  X,
  PanelLeftClose,
} from "lucide-react";

import { sendMessage, checkBackendHealth } from "@/lib/api";
import type {
  ChatResponse,
  Conversation,
  Message,
  Source,
} from "@/types/chat";

const STORAGE_KEY = "rag-knowledge-assistant-conversations";

function createId() {
  return crypto.randomUUID();
}

function createConversation(): Conversation {
  const now = new Date().toISOString();

  return {
    id: createId(),
    title: "New conversation",
    messages: [],
    createdAt: now,
    updatedAt: now,
  };
}

function makeTitle(text: string) {
  const cleaned = text.trim().replace(/\s+/g, " ");
  return cleaned.length > 38
    ? `${cleaned.slice(0, 38)}...`
    : cleaned;
}

function formatTime(value: string) {
  return new Date(value).toLocaleTimeString([], {
    hour: "2-digit",
    minute: "2-digit",
  });
}

function SourceCard({ source }: { source: Source }) {
  return (
    <div className="source-card">
      <div className="source-card-icon">
        <FileText size={17} />
      </div>

      <div className="source-card-content">
        <strong>{source.document_name || "Unknown document"}</strong>
        <span>{source.section || "Unspecified section"}</span>
        <small>
          Pages:{" "}
          {source.pages?.length
            ? source.pages.join(", ")
            : "Not recorded"}
        </small>
      </div>

      <span className="source-reference">
        {source.source_id}
      </span>
    </div>
  );
}

function SourcePanel({
  response,
  onClose,
}: {
  response: ChatResponse;
  onClose: () => void;
}) {
  return (
    <aside className="sources-panel">
      <div className="sources-panel-header">
        <div>
          <span className="eyebrow">EVIDENCE</span>
          <h3>Sources</h3>
        </div>

        <button
          className="icon-button"
          onClick={onClose}
          aria-label="Close sources"
        >
          <X size={18} />
        </button>
      </div>

      <p className="sources-description">
        Documents retrieved to support this answer.
      </p>

      <div className="source-list">
        {response.sources.length ? (
          response.sources.map((source) => (
            <SourceCard
              key={source.source_id}
              source={source}
            />
          ))
        ) : (
          <p className="empty-sources">
            No supporting sources were included.
          </p>
        )}
      </div>

      <div className="integrity-card">
        <ShieldCheck size={17} />
        <div>
          <strong>
            {response.citation_integrity_passed
              ? "Citation integrity passed"
              : "Citation integrity warning"}
          </strong>
          <p>
            {response.invalid_citations.length
              ? `Invalid references: ${response.invalid_citations.join(", ")}`
              : "All cited source identifiers exist in the retrieved source map."}
          </p>
        </div>
      </div>

      <div className="metrics-card">
        <h4>Retrieval metrics</h4>
        <div>
          <span>Retrieved candidates</span>
          <strong>{response.retrieval_candidate_count}</strong>
        </div>
        <div>
          <span>Evidence included</span>
          <strong>{response.included_count}</strong>
        </div>
        <div>
          <span>Context tokens</span>
          <strong>
            {response.context_token_count}/
            {response.context_budget}
          </strong>
        </div>
        {response.timings.total !== undefined && (
          <div>
            <span>Total processing time</span>
            <strong>
              {response.timings.total.toFixed(2)}s
            </strong>
          </div>
        )}
      </div>
    </aside>
  );
}

function AssistantMessage({
  message,
  onShowSources,
}: {
  message: Message;
  onShowSources: (response: ChatResponse) => void;
}) {
  const response = message.response;

  return (
    <article className="assistant-message">
      <div className="assistant-avatar">
        <Sparkles size={17} />
      </div>

      <div className="assistant-message-body">
        <div className="message-author">
          <strong>RAG Assistant</strong>
          <span>{formatTime(message.createdAt)}</span>
        </div>

        <div className="markdown-content">
          <ReactMarkdown remarkPlugins={[remarkGfm]}>
            {message.content}
          </ReactMarkdown>
        </div>

        {message.error && (
          <p className="message-error">{message.error}</p>
        )}

        {response && (
          <div className="message-actions">
            <button
              onClick={() => onShowSources(response)}
              className="source-action"
            >
              <BookOpen size={15} />
              View sources ({response.sources.length})
            </button>

            <span
              className={`answer-status ${
                response.citation_integrity_passed
                  ? "status-valid"
                  : "status-warning"
              }`}
            >
              {response.citation_integrity_passed
                ? "Verified references"
                : "Citation warning"}
            </span>
          </div>
        )}
      </div>
    </article>
  );
}

export default function ChatInterface() {
  const [conversations, setConversations] = useState<
    Conversation[]
  >([]);

  const [activeId, setActiveId] = useState<string | null>(null);
  const [input, setInput] = useState("");
  const [loading, setLoading] = useState(false);
  const [sidebarOpen, setSidebarOpen] = useState(true);
  const [mobileSidebarOpen, setMobileSidebarOpen] =
    useState(false);
  const [sourceResponse, setSourceResponse] =
    useState<ChatResponse | null>(null);
  const [backendReady, setBackendReady] = useState<
    boolean | null
  >(null);
  const [historyLoaded, setHistoryLoaded] = useState(false);

  const textareaRef = useRef<HTMLTextAreaElement>(null);
  const bottomRef = useRef<HTMLDivElement>(null);

  const activeConversation =
    conversations.find((item) => item.id === activeId) || null;

  const messages = activeConversation?.messages || [];

  useEffect(() => {
    try {
      const saved = localStorage.getItem(STORAGE_KEY);

      if (saved) {
        const parsed = JSON.parse(saved);

        if (Array.isArray(parsed)) {
          setConversations(parsed);
          if (parsed.length) {
            setActiveId(parsed[0].id);
          }
        }
      }
    } catch {
      console.error("Could not restore conversation history.");
    }

    setHistoryLoaded(true);
  }, []);

  useEffect(() => {
    if (!historyLoaded) return;

    localStorage.setItem(
      STORAGE_KEY,
      JSON.stringify(conversations)
    );
  }, [conversations, historyLoaded]);

  useEffect(() => {
    checkBackendHealth().then(setBackendReady);

    const interval = window.setInterval(() => {
      checkBackendHealth().then(setBackendReady);
    }, 30000);

    return () => window.clearInterval(interval);
  }, []);

  useEffect(() => {
    bottomRef.current?.scrollIntoView({
      behavior: "smooth",
    });
  }, [messages, loading]);

  const updateConversation = useCallback(
    (
      conversationId: string,
      updater: (conversation: Conversation) => Conversation
    ) => {
      setConversations((current) =>
        current.map((conversation) =>
          conversation.id === conversationId
            ? updater(conversation)
            : conversation
        )
      );
    },
    []
  );

  const startNewChat = () => {
    if (loading) return;

    const conversation = createConversation();

    setConversations((current) => [
      conversation,
      ...current,
    ]);

    setActiveId(conversation.id);
    setInput("");
    setSourceResponse(null);
    setMobileSidebarOpen(false);
    textareaRef.current?.focus();
  };

  const deleteConversation = (id: string) => {
    if (loading) return;

    setConversations((current) =>
      current.filter((item) => item.id !== id)
    );

    if (activeId === id) {
      const remaining = conversations.filter(
        (item) => item.id !== id
      );

      setActiveId(remaining[0]?.id || null);
      setSourceResponse(null);
    }
  };

  const submitMessage = async () => {
    const query = input.trim();

    if (!query || loading) return;

    let conversation = activeConversation;

    if (!conversation) {
      conversation = createConversation();

      setConversations((current) => [
        conversation!,
        ...current,
      ]);

      setActiveId(conversation.id);
    }

    const conversationId = conversation.id;

    const userMessage: Message = {
      id: createId(),
      role: "user",
      content: query,
      createdAt: new Date().toISOString(),
    };

    const assistantMessageId = createId();

    const assistantPlaceholder: Message = {
      id: assistantMessageId,
      role: "assistant",
      content: "",
      createdAt: new Date().toISOString(),
    };

    const isFirstMessage = conversation.messages.length === 0;

    updateConversation(conversationId, (current) => ({
      ...current,
      title: isFirstMessage
        ? makeTitle(query)
        : current.title,
      messages: [
        ...current.messages,
        userMessage,
        assistantPlaceholder,
      ],
      updatedAt: new Date().toISOString(),
    }));

    setInput("");
    setLoading(true);
    setSourceResponse(null);

    try {
      const response = await sendMessage(query);

      updateConversation(conversationId, (current) => ({
        ...current,
        messages: current.messages.map((message) =>
          message.id === assistantMessageId
            ? {
                ...message,
                content: response.answer,
                response,
              }
            : message
        ),
        updatedAt: new Date().toISOString(),
      }));

    } catch (error) {
      const message =
        error instanceof Error
          ? error.message
          : "An unexpected error occurred.";

      updateConversation(conversationId, (current) => ({
        ...current,
        messages: current.messages.map((item) =>
          item.id === assistantMessageId
            ? {
                ...item,
                content:
                  "I couldn't process your question. Please try again.",
                error: message,
              }
            : item
        ),
      }));

    } finally {
      setLoading(false);
      textareaRef.current?.focus();
    }
  };

  const handleKeyDown = (
    event: React.KeyboardEvent<HTMLTextAreaElement>
  ) => {
    if (event.key === "Enter" && !event.shiftKey) {
      event.preventDefault();
      submitMessage();
    }
  };

  return (
    <main className="app-shell">
      {mobileSidebarOpen && (
        <button
          className="mobile-overlay"
          onClick={() => setMobileSidebarOpen(false)}
          aria-label="Close sidebar"
        />
      )}

      <aside
        className={`sidebar ${
          sidebarOpen ? "sidebar-open" : "sidebar-collapsed"
        } ${mobileSidebarOpen ? "mobile-open" : ""}`}
      >
        <div className="sidebar-top">
          <div className="brand">
            <div className="brand-icon">
              <Sparkles size={19} />
            </div>

            {sidebarOpen && (
              <div className="brand-text">
                <strong>Knowledge</strong>
                <span>ASSISTANT</span>
              </div>
            )}
          </div>

          <button
            className="icon-button sidebar-collapse"
            onClick={() => setSidebarOpen((value) => !value)}
            aria-label="Toggle sidebar"
          >
            <PanelLeftClose size={18} />
          </button>
        </div>

        <button
          className="new-chat-button"
          onClick={startNewChat}
          disabled={loading}
        >
          <Plus size={18} />
          {sidebarOpen && <span>New chat</span>}
        </button>

        {sidebarOpen && (
          <>
            <div className="sidebar-section-label">
              RECENT CONVERSATIONS
            </div>

            <div className="conversation-list">
              {conversations.map((conversation) => (
                <div
                  key={conversation.id}
                  className={`conversation-item ${
                    activeId === conversation.id
                      ? "conversation-active"
                      : ""
                  }`}
                >
                  <button
                    className="conversation-select"
                    onClick={() => {
                      setActiveId(conversation.id);
                      setSourceResponse(null);
                      setMobileSidebarOpen(false);
                    }}
                  >
                    <MessageSquare size={15} />
                    <span>{conversation.title}</span>
                  </button>

                  <button
                    className="conversation-delete"
                    onClick={() =>
                      deleteConversation(conversation.id)
                    }
                    aria-label="Delete conversation"
                    title="Delete conversation"
                  >
                    <Trash2 size={14} />
                  </button>
                </div>
              ))}

              {!conversations.length && (
                <p className="empty-history">
                  Your conversations will appear here.
                </p>
              )}
            </div>
          </>
        )}

        <div className="sidebar-footer">
          <div className="backend-indicator">
            <span
              className={`status-dot ${
                backendReady ? "online" : "offline"
              }`}
            />
            {sidebarOpen && (
              <span>
                {backendReady === null
                  ? "Checking backend..."
                  : backendReady
                    ? "Backend connected"
                    : "Backend unavailable"}
              </span>
            )}
          </div>

          {sidebarOpen && (
            <span className="version-label">
              RAG Knowledge Assistant
            </span>
          )}
        </div>
      </aside>

      <section className="main-workspace">
        <header className="topbar">
          <div className="topbar-left">
            <button
              className="icon-button mobile-menu-button"
              onClick={() => setMobileSidebarOpen(true)}
              aria-label="Open sidebar"
            >
              <Menu size={20} />
            </button>

            <span className="workspace-title">
              {activeConversation?.title || "New conversation"}
            </span>

            <ChevronDown size={15} className="title-chevron" />
          </div>

          <div className="topbar-right">
            <span className="model-label">
              <span className="model-dot" />
              Gemini · Hybrid RAG
            </span>

            <button
              className="icon-button"
              title="Conversation options"
              aria-label="Conversation options"
            >
              <MoreHorizontal size={20} />
            </button>
          </div>
        </header>

        <div className="workspace-body">
          <div className="chat-column">
            {!messages.length ? (
              <div className="welcome-screen">
                <div className="welcome-icon">
                  <Sparkles size={25} />
                </div>

                <span className="eyebrow">
                  YOUR KNOWLEDGE WORKSPACE
                </span>

                <h1>
                  What would you like
                  <br />
                  to <span>understand?</span>
                </h1>

                <p>
                  Ask questions about your documents.
                  Your assistant retrieves relevant evidence
                  and generates answers grounded in your knowledge base.
                </p>

                <div className="suggestion-grid">
                  {[
                    {
                      icon: <BookOpen size={18} />,
                      title: "Explain my research",
                      prompt:
                        "Summarize the main research problem and objectives in my documents.",
                    },
                    {
                      icon: <FileText size={18} />,
                      title: "Find key information",
                      prompt:
                        "What are the main technologies discussed in my documents?",
                    },
                    {
                      icon: <ShieldCheck size={18} />,
                      title: "Compare concepts",
                      prompt:
                        "Compare the main approaches discussed in my documents.",
                    },
                    {
                      icon: <Clock3 size={18} />,
                      title: "Explore architecture",
                      prompt:
                        "Explain the proposed system architecture in my documents.",
                    },
                  ].map((suggestion) => (
                    <button
                      className="suggestion-card"
                      key={suggestion.title}
                      onClick={() => setInput(suggestion.prompt)}
                    >
                      <span>{suggestion.icon}</span>
                      <strong>{suggestion.title}</strong>
                      <small>{suggestion.prompt}</small>
                    </button>
                  ))}
                </div>
              </div>
            ) : (
              <div className="messages-container">
                {messages.map((message) =>
                  message.role === "user" ? (
                    <article
                      className="user-message"
                      key={message.id}
                    >
                      <div className="user-message-content">
                        {message.content}
                      </div>
                    </article>
                  ) : (
                    <AssistantMessage
                      key={message.id}
                      message={message}
                      onShowSources={setSourceResponse}
                    />
                  )
                )}

                {loading && (
                  <div className="assistant-message loading-message">
                    <div className="assistant-avatar">
                      <Sparkles size={17} />
                    </div>
                    <div className="loading-indicator">
                      <span />
                      <span />
                      <span />
                      <p>Searching your knowledge base...</p>
                    </div>
                  </div>
                )}

                <div ref={bottomRef} />
              </div>
            )}

            <div className="composer-area">
              <div className="composer">
                <textarea
                  ref={textareaRef}
                  value={input}
                  onChange={(event) => setInput(event.target.value)}
                  onKeyDown={handleKeyDown}
                  placeholder="Ask anything about your documents..."
                  rows={1}
                  disabled={loading}
                />

                <div className="composer-footer">
                  <span className="composer-hint">
                    <ShieldCheck size={13} />
                    Answers grounded in your documents
                  </span>

                  <button
                    className="send-button"
                    onClick={submitMessage}
                    disabled={!input.trim() || loading}
                    aria-label="Send message"
                  >
                    <Send size={17} />
                  </button>
                </div>
              </div>

              <p className="disclaimer">
                AI-generated answers may contain errors.
                Always verify important information against the sources.
              </p>
            </div>
          </div>

          {sourceResponse && (
            <SourcePanel
              response={sourceResponse}
              onClose={() => setSourceResponse(null)}
            />
          )}
        </div>
      </section>
    </main>
  );
}
