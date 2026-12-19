# Agentic AI with JavaScript & TypeScript

> A practical, level-by-level course covering LLM foundations, tool-using agents, memory, RAG, MCP, multi-agent systems, evaluation, and production deployment.

## Table of Contents

- [Course Overview & Prerequisites](#1-course-overview--prerequisites)
- [Level 1 – AI & LLM Foundations](#2-level-1--ai--llm-foundations)
- [Level 2 – AI Agents & Tool Calling](#3-level-2--ai-agents--tool-calling)
- [Level 3 – Memory Systems & Human-in-the-Loop](#4-level-3--memory-systems--human-in-the-loop)
- [Level 4 – RAG (Retrieval-Augmented Generation)](#5-level-4--rag-retrieval-augmented-generation)
- [Level 5 – MCP (Model Context Protocol)](#6-level-5--mcp-model-context-protocol)
- [Level 6 – Multi-Agent Systems](#7-level-6--multi-agent-systems)
- [Level 7 – Evaluation, Guardrails & Observability](#8-level-7--evaluation-guardrails--observability)
- [Level 8 – Deployment & Production Patterns](#9-level-8--deployment--production-patterns)
- [Glossary](#10-glossary)

---

## 1. Course Overview & Prerequisites

### 1.1 What this course builds

By the end, you will have built production-shaped AI agents in JavaScript/TypeScript, covering:

A raw LLM wrapper → Level 1

A tool-using agent → Level 2

A memory-enabled agent with human approval → Level 3

A knowledge-grounded RAG agent → Level 4

A protocol-connected agent using MCP → Level 5

(Advanced) Multi-agent orchestration, evaluation, and deployment → Levels 6–8

### 1.2 Prerequisites

| Requirement | Why |
| --- | --- |
| Node.js 20+ | Modern ESM support, fetch built-in |
| npm / pnpm / bun | Package management |
| Basic JS/TS (async/await, modules) | All course code is JS/TS |
| An LLM API key (OpenAI, Anthropic, or local via Ollama) | To call models |
| Git + a GitHub account | To version and publish your work |
| Basic REST/JSON knowledge | Tool calling and MCP use JSON-RPC |

### 1.3 Project setup (do this once)

```bash
mkdir agentic-ai-course && cd agentic-ai-course
npm init -y
npm pkg set type="module"
npm install openai @langchain/openai @langchain/core langchain @langchain/langgraph
npm install -D typescript tsx dotenv
npm install zod   # schema validation for tools
```

Create a .env file (never commit this):

```bash
OPENAI_API_KEY=sk-...
# Optional: TAVILY_API_KEY=... for web search tool
```

- Add .env to .gitignore:

```text
node_modules/
.env
dist/
*.log
```

### 1.4 The mental model of the whole course

```text
LLM (Level 1)
   │  + tools
   ▼
Agent (Level 2)
   │  + memory + human approval
   ▼
Stateful Agent (Level 3)
   │  + external knowledge
   ▼
RAG Agent (Level 4)
   │  + standardised tool protocol
   ▼
MCP-connected Agent (Level 5)
   │  + other agents
   ▼
Multi-Agent System (Level 6+)
```

## 2. Level 1 – AI & LLM Foundations

### 2.1 How an LLM actually works

An LLM is a next-token predictor. It does not "think" in the human sense — it repeatedly predicts the most probable next token given all previous tokens.

```text
Input: "The capital of France is"
         │
         ▼
   ┌─────────────┐
   │  Tokenizer  │  →  ["The", " capital", " of", " France", " is"]
   └─────────────┘
         │
         ▼
   ┌─────────────┐
   │  Transformer│  →  probability distribution over vocab
   └─────────────┘
         │
         ▼
   " Paris"  (highest probability token)
```

### 2.2 Tokens – the currency of LLMs

Token ≈ 4 characters of English text ≈ 0.75 words.

"Hello, world!" → ~3–4 tokens.

1,000 tokens ≈ 750 words.

```js
// Rough token estimate (no library) – good for budgeting
function estimateTokens(text) {
  return Math.ceil(text.length / 4);
}
console.log(estimateTokens("The quick brown fox jumps over the lazy dog"));
// ~11 tokens
```

Why it matters: Every API call is priced per token (input + output), and every model has a context window limit (e.g., 128k tokens for GPT-4o).

### 2.3 The context window

The context window is the total tokens the model can attend to in one call:

```text
┌──────────────────────────────────────────────┐
│  CONTEXT WINDOW (e.g., 128,000 tokens)       │
│  ┌────────────────────────────────────────┐  │
│  │ System prompt        (~500 tokens)     │  │
│  │ Conversation history (~2,000 tokens)   │  │
│  │ Retrieved documents  (~8,000 tokens)   │  │
│  │ User message         (~50 tokens)      │  │
│  │ ────────────────────────────────────   │  │
│  │ Output budget        (~500 tokens)     │  │
│  └────────────────────────────────────────┘  │
└──────────────────────────────────────────────┘
```

If you exceed it, you must truncate, summarise, or retrieve — this is exactly why RAG (Level 4) exists.

### 2.4 Temperature, top-p, and determinism

| Parameter | Range | Effect |
| --- | --- | --- |
| temperature | 0 – 2 | 0 = deterministic, 1 = creative, >1 = chaotic |
| top_p | 0 – 1 | Nucleus sampling; usually leave at 1 |
| max_tokens | int | Hard cap on output length |
| seed | int | (Some providers) for reproducibility |

Rule of thumb: temperature: 0 for tool calling / structured output; 0.7 for creative writing.

### 2.5 First working LLM call

```js
// level-1/hello-llm.js
import OpenAI from "openai";
import "dotenv/config";

const client = new OpenAI({ apiKey: process.env.OPENAI_API_KEY });

async function ask(prompt, { temperature = 0.7, maxTokens = 300 } = {}) {
  const res = await client.chat.completions.create({
    model: "gpt-4o-mini",
    messages: [
      { role: "system", content: "You are a concise assistant." },
      { role: "user", content: prompt },
    ],
    temperature,
    max_tokens: maxTokens,
  });

  // Usage reporting – critical for cost awareness
  console.log("Usage:", res.usage);
  return res.choices[0].message.content;
}

const answer = await ask("Explain embeddings to a 10-year-old.");
console.log(answer);
```

### 2.6 System vs user vs assistant roles

```js
messages: [
  { role: "system",    content: "You are a senior JS engineer. Answer in bullet points." },
  { role: "user",      content: "How do I debounce a function?" },
  { role: "assistant", content: "Here are the key points: ..." }, // prior turn
  { role: "user",      content: "Now show me a TypeScript version." },
]
```

system – persistent instructions / persona. Sets behaviour.

user – the human's input.

assistant – the model's prior replies (for multi-turn context).

### 2.7 Streaming responses

Streaming improves UX (first token arrives in ~200ms instead of waiting for the full reply).

```js
async function streamAnswer(prompt) {
  const stream = await client.chat.completions.create({
    model: "gpt-4o-mini",
    messages: [{ role: "user", content: prompt }],
    stream: true,
  });

  for await (const chunk of stream) {
    const token = chunk.choices[0]?.delta?.content ?? "";
    process.stdout.write(token);
  }
  console.log(); // newline
}

await streamAnswer("Write a haiku about async JavaScript.");
```

### 2.8 Why an LLM alone is not an agent

| Capability | LLM | Agent |
| --- | --- | --- |
| Answer from training data | ✅ | ✅ |
| Access live data | ❌ | ✅ (tools) |
| Take actions (send email, write DB) | ❌ | ✅ (tools) |
| Multi-step reasoning with loop | ❌ (single pass) | ✅ |
| Persist memory across sessions | ❌ | ✅ |
| Self-correct from tool errors | ❌ | ✅ |

Key insight: The LLM is the brain. The agent is the brain plus a loop, tools, memory, and a controller that decides when to stop.

### 2.9 Common pitfalls at Level 1

- Pitfall: Sending 50k tokens of context on every call. → Fix: trim history, summarise, or move to RAG.

- Pitfall: Trusting the model to output valid JSON. → Fix: use structured outputs / response_format or Zod schemas.

- Pitfall: Hard-coding API keys. → Fix: process.env + .env + .gitignore.

- Pitfall: Using temperature: 1 for tool calls. → Fix: temperature: 0.

- Pitfall: Ignoring usage in the response. → Fix: log it; build a cost dashboard early.

### 2.10 Level 1 exercises

- Build a CLI chatbot that remembers the last 5 turns (in-memory array).

- Add a /tokens command that reports total tokens used in the session.

- Stream responses token-by-token to the terminal.

- Compare temperature: 0 vs 1 on the same prompt 3 times each and record differences.

## 3. Level 2 – AI Agents & Tool Calling

### 3.1 The agent loop

An agent is a loop where the LLM decides the next action:

```text
┌─────────────────────────────────────────────────────────┐
│                    AGENT LOOP                           │
│                                                         │
│   ┌──────────────┐                                      │
│   │  User goal   │                                      │
│   └──────┬───────┘                                      │
│          ▼                                              │
│   ┌──────────────┐    tool call?    ┌──────────────┐    │
│   │  LLM reasons │ ───────────────► │ Execute tool │    │
│   └──────┬───────┘                   └──────┬───────┘    │
│          │ no tool call                     │ result     │
│          ▼                                  ▼            │
│   ┌──────────────┐                   ┌──────────────┐    │
│   │ Final answer │ ◄─────────────────│ Feed result  │    │
│   └──────────────┘     (loop back)   │ back to LLM  │    │
│                                      └──────────────┘    │
└─────────────────────────────────────────────────────────┘
```

The loop terminates when the model emits a final answer (no tool call) or a max-iteration guard fires.

### 3.2 What is tool calling?

Tool calling lets the model request a function invocation with structured arguments. The model does not execute the function — your code does, then returns the result.

Flow:

You send tools (name, description, JSON schema) + user message.

Model returns tool_calls: [{ name, arguments }].

Your code runs the matching JS function.

You append the tool result as a tool role message.

Model continues — possibly calls more tools or answers.

### 3.3 Defining a tool with Zod (LangChain.js)

```js
// level-2/weather-tool.js
import { tool } from "@langchain/core/tools";
import { z } from "zod";

export const getWeather = tool(
  async ({ location, unit = "celsius" }) => {
    // Replace with a real API call (OpenWeather, etc.)
    const fake = { "San Francisco": 22, "London": 15, "Tokyo": 28 };
    const temp = fake[location] ?? 20;
    return `${location}: ${temp}°${unit === "celsius" ? "C" : "F"}, sunny`;
  },
  {
    name: "get_weather",
    description:
      "Get the current weather for a city. Use when the user asks about weather.",
    schema: z.object({
      location: z.string().describe("City name, e.g. 'San Francisco'"),
      unit: z.enum(["celsius", "fahrenheit"]).optional().default("celsius"),
    }),
  }
);
```

Tool description is prompt engineering. The model picks tools based on the description — write it like you're explaining to a junior dev when to call it.

### 3.4 Manual tool-calling loop (OpenAI SDK)

This is the clearest way to understand the loop:

```js
// level-2/manual-agent.js
import OpenAI from "openai";
import "dotenv/config";

const client = new OpenAI();
const TOOLS = [{
  type: "function",
  function: {
    name: "get_weather",
    description: "Get current weather for a city",
    parameters: {
      type: "object",
      properties: {
        location: { type: "string" },
      },
      required: ["location"],
    },
  },
}];

const registry = {
  get_weather: async ({ location }) => `Weather in ${location}: 22°C, sunny`,
};

async function runAgent(userMessage, maxIterations = 5) {
  const messages = [{ role: "user", content: userMessage }];

  for (let i = 0; i < maxIterations; i++) {
    const res = await client.chat.completions.create({
      model: "gpt-4o-mini",
      messages,
      tools: TOOLS,
      temperature: 0,
    });

    const msg = res.choices[0].message;
    messages.push(msg);

    // No tool calls → final answer
    if (!msg.tool_calls?.length) return msg.content;

    // Execute every requested tool
    for (const call of msg.tool_calls) {
      const fn = registry[call.function.name];
      const args = JSON.parse(call.function.arguments);
      const result = fn ? await fn(args) : `Unknown tool: ${call.function.name}`;
      messages.push({
        role: "tool",
        tool_call_id: call.id,
        content: String(result),
      });
    }
  }
  return "Max iterations reached.";
}

console.log(await runAgent("What's the weather in Tokyo?"));
```

### 3.5 Tool calling with LangChain.js

```js
// level-2/langchain-agent.js
import { ChatOpenAI } from "@langchain/openai";
import { getWeather } from "./weather-tool.js";
import { HumanMessage, ToolMessage } from "@langchain/core/messages";

const model = new ChatOpenAI({ model: "gpt-4o-mini", temperature: 0 })
  .bindTools([getWeather]);

async function run(userText) {
  const messages = [new HumanMessage(userText)];

  for (let i = 0; i < 5; i++) {
    const aiMsg = await model.invoke(messages);
    messages.push(aiMsg);

    if (!aiMsg.tool_calls?.length) return aiMsg.content;

    for (const tc of aiMsg.tool_calls) {
      const result = await getWeather.invoke(tc.args);
      messages.push(new ToolMessage({
        tool_call_id: tc.id,
        content: String(result),
      }));
    }
  }
  return "Max iterations reached.";
}

console.log(await run("Weather in London and Tokyo?"));
```

### 3.6 LangGraph – the stateful graph model

LangGraph models an agent as a graph:

Nodes = steps (LLM call, tool execution, router).

Edges = transitions (conditional based on state).

State = shared object passed between nodes.

```text
       ┌─────────────┐
       │   START     │
       └──────┬──────┘
              ▼
       ┌─────────────┐
       │   agent     │◄────────────┐
       │  (LLM node) │             │
       └──────┬──────┘             │
              │ conditional        │
              ▼                    │
   ┌──────────┴──────────┐         │
   │ tool_calls?         │         │
   └────┬───────────┬────┘         │
        │ yes       │ no           │
        ▼           ▼              │
   ┌─────────┐   ┌───────┐         │
   │  tools  │   │  END  │         │
   └────┬────┘   └───────┘         │
        └──────────────────────────┘
```

### 3.7 Building a LangGraph agent (full example)

```js
// level-2/graph-agent.js
import { StateGraph, MessagesAnnotation } from "@langchain/langgraph";
import { ToolNode } from "@langchain/langgraph/prebuilt";
import { ChatOpenAI } from "@langchain/openai";
import { getWeather } from "./weather-tool.js";

const tools = [getWeather];
const model = new ChatOpenAI({ model: "gpt-4o-mini", temperature: 0 })
  .bindTools(tools);

// Node: call the LLM
async function callModel(state) {
  const response = await model.invoke(state.messages);
  return { messages: [response] };
}

// Conditional edge: route to tools or end
function routeAfterModel(state) {
  const last = state.messages.at(-1);
  return last?.tool_calls?.length ? "tools" : "__end__";
}

const graph = new StateGraph(MessagesAnnotation)
  .addNode("agent", callModel)
  .addNode("tools", new ToolNode(tools))
  .addEdge("__start__", "agent")
  .addConditionalEdges("agent", routeAfterModel, {
    tools: "tools",
    __end__: "__end__",
  })
  .addEdge("tools", "agent") // loop back after tools
  .compile();

const result = await graph.invoke({
  messages: [{ role: "user", content: "Compare weather in London and Tokyo." }],
});
console.log(result.messages.at(-1).content);
```

### 3.8 Tool design best practices

| Principle | Example |
| --- | --- |
| One tool = one job | get_weather not get_weather_and_news |
| Descriptive name | search_customer_by_email > lookup |
| Rich description | Say when to use it, not just what it does |
| Typed schema | Zod with .describe() on each field |
| Structured return | Return JSON-serialisable data, not prose |
| Idempotent | Safe to retry on failure |
| Fail gracefully | Return { error: "..." } instead of throwing |
| Timeout | Wrap network calls in AbortSignal.timeout(5000) |

### 3.9 Handling tool errors

```js
async function safeTool(fn, args) {
  try {
    return await fn(args);
  } catch (err) {
    // Return the error as data so the model can self-correct
    return JSON.stringify({ error: err.message, args });
  }
}
```

Why: If a tool throws, the agent crashes. If the tool returns an error object, the model can see it and try a different approach — true self-correction.

### 3.10 Common pitfalls at Level 2

- Pitfall: Model calls a tool in an infinite loop. → Fix: maxIterations guard + clear tool descriptions.

- Pitfall: Tool args fail JSON.parse. → Fix: wrap in try/catch, return error to model.

- Pitfall: Too many tools (>20) confuses selection. → Fix: group tools or use a router.

- Pitfall: Tool description too vague. → Fix: write "Use this when the user asks X" explicitly.

- Pitfall: No timeout on external API. → Fix: AbortSignal.timeout().

- Pitfall: Forgetting temperature: 0. → Fix: set it for deterministic tool selection.

### 3.11 Level 2 exercises

- Build a calculator agent with tools add, subtract, multiply, divide.

- Add a web search tool (Tavily or DuckDuckGo API) and answer "what's new in JS this week?"

- Add a maxIterations guard and test it with a deliberately circular prompt.

- Log every tool call (name, args, result, duration) to a calls.jsonl file.

## 4. Level 3 – Memory Systems & Human-in-the-Loop

### 4.1 Why memory matters

Without memory, every agent call starts from zero. With memory, agents can:

Remember user preferences across sessions.

Avoid repeating failed actions.

Maintain multi-turn coherence.

- Build a knowledge base from past interactions.

### 4.2 Memory taxonomy

```text
┌──────────────────────────────────────────────────────────┐
│                    MEMORY TYPES                          │
├──────────────────────────────────────────────────────────┤
│  SHORT-TERM (within a session)                           │
│   • Conversation buffer  – raw message list              │
│   • Sliding window       – last N messages               │
│   • Summary memory       – LLM-compressed history        │
├──────────────────────────────────────────────────────────┤
│  LONG-TERM (across sessions)                             │
│   • Vector store         – semantic recall               │
│   • Key-value store      – user profiles, settings       │
│   • Graph store          – relationships (Neo4j)         │
│   • Episodic             – what happened, when           │
│   • Semantic             – facts about the world         │
│   • Procedural           – how to do things              │
└──────────────────────────────────────────────────────────┘
```

### 4.3 Conversation buffer memory (simple)

```js
// level-3/buffer-memory.js
class ConversationBuffer {
  constructor(maxTurns = 10) {
    this.messages = [];
    this.maxTurns = maxTurns;
  }

  add(role, content) {
    this.messages.push({ role, content });
    // Sliding window: keep only last N turns (2 messages per turn)
    if (this.messages.length > this.maxTurns * 2) {
      this.messages = this.messages.slice(-this.maxTurns * 2);
    }
  }

  toPrompt() {
    return this.messages;
  }
}

const memory = new ConversationBuffer(5);
memory.add("user", "My name is Alice.");
memory.add("assistant", "Hi Alice!");
memory.add("user", "What's my name?");
// LLM receives the full buffer, so it can answer "Alice".
```

### 4.4 Summary memory (for long conversations)

When the buffer exceeds the context budget, summarise the older half:

```js
async function summariseHistory(client, messages) {
  const res = await client.chat.completions.create({
    model: "gpt-4o-mini",
    messages: [
      { role: "system", content: "Summarise this conversation in 3 sentences, preserving facts and user preferences." },
      { role: "user", content: JSON.stringify(messages) },
    ],
    temperature: 0,
  });
  return res.choices[0].message.content;
}

// When messages.length > threshold:
// memory = [system summary] + recentMessages
```

### 4.5 LangGraph checkpointer (persistent state)

LangGraph's checkpointer persists the graph state across invocations — this is the production way to add memory.

```js
// level-3/checkpointer.js
import { MemorySaver } from "@langchain/langgraph";
import { StateGraph, MessagesAnnotation } from "@langchain/langgraph";
import { ToolNode } from "@langchain/langgraph/prebuilt";
import { ChatOpenAI } from "@langchain/openai";
import { getWeather } from "../level-2/weather-tool.js";

const checkpointer = new MemorySaver(); // in-memory; use Postgres/SQLite in prod

const model = new ChatOpenAI({ model: "gpt-4o-mini", temperature: 0 })
  .bindTools([getWeather]);

const graph = new StateGraph(MessagesAnnotation)
  .addNode("agent", async (state) => ({
    messages: [await model.invoke(state.messages)],
  }))
  .addNode("tools", new ToolNode([getWeather]))
  .addEdge("__start__", "agent")
  .addConditionalEdges(
    "agent",
    (s) => (s.messages.at(-1)?.tool_calls?.length ? "tools" : "__end__"),
    { tools: "tools", __end__: "__end__" }
  )
  .addEdge("tools", "agent")
  .compile({ checkpointer });

// Same thread_id → same conversation memory
const config = { configurable: { thread_id: "user-alice-123" } };

await graph.invoke(
  { messages: [{ role: "user", content: "My name is Alice." }] },
  config
);

const res = await graph.invoke(
  { messages: [{ role: "user", content: "What's my name?" }] },
  config
);
console.log(res.messages.at(-1).content); // "Alice"
```

Key concept: thread_id is the memory key. Different users → different thread_id → isolated memory.

### 4.6 Persistent checkpointer (production)

```js
// Use a real DB for production memory
import { PostgresSaver } from "@langchain/langgraph-checkpoint-postgres";

const checkpointer = PostgresSaver.fromConnString(process.env.DATABASE_URL);
await checkpointer.setup(); // creates tables

// ...compile({ checkpointer }) as before
```

### 4.7 Vector memory (semantic recall)

- Store facts as embeddings; retrieve by similarity:

```js
// level-3/vector-memory.js
import { OpenAIEmbeddings } from "@langchain/openai";
import { MemoryVectorStore } from "langchain/vectorstores/memory";

const store = new MemoryVectorStore(new OpenAIEmbeddings());

// Store a fact
await store.addDocuments([{ pageContent: "User Alice prefers dark mode and TypeScript." }]);

// Recall relevant facts
const recalled = await store.similaritySearch("What does Alice prefer?", 2);
console.log(recalled.map(d => d.pageContent));
```

When to use: user profiles, long-term preferences, "remember that I like X" commands.

### 4.8 Human-in-the-Loop (HITL)

HITL is a deliberate pause where the agent asks a human before proceeding. Use it for:

High-impact actions (send email, delete data, make payment).

Ambiguous decisions.

Compliance / approval workflows.

### 4.9 HITL pattern 1 – interrupt before a tool

```js
// level-3/hitl-interrupt.js
import { StateGraph, MessagesAnnotation, interrupt, Command } from "@langchain/langgraph";

const DANGEROUS_TOOLS = new Set(["send_email", "delete_record"]);

async function callModel(state) {
  const response = await model.invoke(state.messages);
  return { messages: [response] };
}

async function executeTools(state) {
  const last = state.messages.at(-1);
  const calls = last.tool_calls ?? [];

  // Pause if any dangerous tool is requested
  const needsApproval = calls.some(c => DANGEROUS_TOOLS.has(c.name));
  if (needsApproval) {
    const decision = interrupt({
      question: "Approve these actions?",
      toolCalls: calls,
    });
    if (decision !== "approve") {
      return {
        messages: [{
          role: "tool",
          content: "Action cancelled by human.",
          tool_call_id: calls[0].id,
        }],
      };
    }
  }

  // Proceed with execution
  const results = [];
  for (const c of calls) {
    const result = await toolRegistry[c.name](c.args);
    results.push({ role: "tool", content: String(result), tool_call_id: c.id });
  }
  return { messages: results };
}

const graph = new StateGraph(MessagesAnnotation)
  .addNode("agent", callModel)
  .addNode("tools", executeTools)
  .addEdge("__start__", "agent")
  .addConditionalEdges(
    "agent",
    (s) => (s.messages.at(-1)?.tool_calls?.length ? "tools" : "__end__"),
    { tools: "tools", __end__: "__end__" }
  )
  .addEdge("tools", "agent")
  .compile({ checkpointer: new MemorySaver() });

// Run — will pause at the interrupt
const config = { configurable: { thread_id: "hitl-demo" } };
await graph.invoke(
  { messages: [{ role: "user", content: "Email Bob the report." }] },
  config
);

// Human resumes with approval
await graph.invoke(
  new Command({ resume: "approve" }),
  config
);
```

### 4.10 HITL pattern 2 – simple approval callback

For simpler apps, wrap tool execution with an approval check:

```js
async function withApproval(toolName, args, askHuman) {
  const approved = await askHuman(`Allow ${toolName}(${JSON.stringify(args)})? [y/N]`);
  if (!approved) return "Cancelled by human.";
  return await toolRegistry[toolName](args);
}
```

### 4.11 Common pitfalls at Level 3

- Pitfall: Storing raw conversation history forever → context overflow. → Fix: sliding window + summarisation.

- Pitfall: Shared thread_id across users → data leak. → Fix: one thread per user/session.

- Pitfall: In-memory MemorySaver in production → lost on restart. → Fix: Postgres/SQLite checkpointer.

- Pitfall: HITL interrupt never resumed → stuck thread. → Fix: expiry policy or admin resume endpoint.

- Pitfall: Vector memory stores PII unencrypted. → Fix: encrypt at rest, redact before embedding.

### 4.12 Level 3 exercises

- Build a chatbot that remembers the user's name across separate runs using a file-based checkpointer.

- Add a "forget everything" command that clears the thread's memory.

- Implement an approval flow for a send_email tool using interrupt().

- Store user preferences in a vector store and recall them on each new session.

## 5. Level 4 – RAG (Retrieval-Augmented Generation)

### 5.1 What RAG solves

LLMs have two limits: training cutoff and no access to your private data. RAG fixes both by retrieving relevant documents and injecting them into the prompt at query time.

### 5.2 The RAG pipeline

```text
┌──────────────────────────────────────────────────────────────┐
│                    INGESTION (offline)                       │
│                                                              │
│  Documents → Load → Split → Embed → Store in vector DB       │
│  (PDF, MD,   (text  (chunks (vectors  (Pinecone,            │
│   HTML, DB)   extract)  ~1k)   float[])  Qdrant, pgvector)  │
└──────────────────────────────────────────────────────────────┘

┌──────────────────────────────────────────────────────────────┐
│                    QUERY (online)                            │
│                                                              │
│  User query → Embed → Similarity search → Top-K chunks       │
│                                                              │
│  Prompt = [system] + [retrieved chunks] + [user query]       │
│                                                              │
│  LLM → Answer grounded in retrieved context                  │
└──────────────────────────────────────────────────────────────┘
```

### 5.3 Chunking strategies

| Strategy | When to use |
| --- | --- |
| Fixed-size (e.g., 1000 chars, 100 overlap) | Default, fast |
| Recursive (split on \n\n, \n, ., ) | Preserves structure |
| Semantic (split on meaning shifts) | Best quality, slower |
| Markdown-aware (split on headings) | Docs, wikis |
| Code-aware (split on functions/classes) | Source code |

```js
import { RecursiveCharacterTextSplitter } from "langchain/text_splitter";

const splitter = new RecursiveCharacterTextSplitter({
  chunkSize: 1000,
  chunkOverlap: 150, // overlap prevents cutting mid-sentence
  separators: ["\n\n", "\n", ". ", " ", ""],
});

const chunks = await splitter.splitDocuments(rawDocuments);
// Each chunk: { pageContent: "...", metadata: { source: "handbook.pdf", page: 12 } }
```

Why overlap? A sentence split across two chunks loses meaning in both. 10–15% overlap keeps context intact.

### 5.4 Embeddings

An embedding is a vector (array of floats) representing text meaning. Similar texts → similar vectors.

```js
import { OpenAIEmbeddings } from "@langchain/openai";

const embeddings = new OpenAIEmbeddings({ model: "text-embedding-3-small" });

const [vec] = await embeddings.embedDocuments(["The cat sat on the mat."]);
console.log(vec.length); // 1536 dimensions
```

Similarity is measured with cosine similarity:

```js
function cosineSimilarity(a, b) {
  let dot = 0, normA = 0, normB = 0;
  for (let i = 0; i < a.length; i++) {
    dot += a[i] * b[i];
    normA += a[i] ** 2;
    normB += b[i] ** 2;
  }
  return dot / (Math.sqrt(normA) * Math.sqrt(normB));
}
```

### 5.5 Vector databases

| DB | Best for |
| --- | --- |
| MemoryVectorStore (LangChain) | Prototyping, tests |
| pgvector (Postgres) | Existing Postgres users |
| Qdrant | Self-hosted, fast |
| Pinecone | Managed, serverless |
| Weaviate | Hybrid search built-in |
| Chroma | Local dev, simple |

### 5.6 Full RAG example (in-memory)

```js
// level-4/rag-basic.js
import { RecursiveCharacterTextSplitter } from "langchain/text_splitter";
import { OpenAIEmbeddings, ChatOpenAI } from "@langchain/openai";
import { MemoryVectorStore } from "langchain/vectorstores/memory";
import { Document } from "@langchain/core/documents";
import "dotenv/config";

// 1. Load (simulate with a string; in real life use PDFLoader, etc.)
const rawDocs = [
  new Document({
    pageContent: `Refund Policy: Customers may request a full refund within 30 days
    of purchase. Refunds are processed within 5 business days. Digital products
    are non-refundable once downloaded.`,
    metadata: { source: "refund-policy.md" },
  }),
  new Document({
```

    pageContent: `Shipping Policy: Standard shipping takes 3-5 business days.
    Express shipping is available for $15 and takes 1-2 business days.`,
    metadata: { source: "shipping-policy.md" },
  }),
];

// 2. Split
const splitter = new RecursiveCharacterTextSplitter({ chunkSize: 300, chunkOverlap: 50 });
const chunks = await splitter.splitDocuments(rawDocs);

// 3. Embed + Store
const embeddings = new OpenAIEmbeddings({ model: "text-embedding-3-small" });
const store = await MemoryVectorStore.fromDocuments(chunks, embeddings);

// 4. Retrieve
const retriever = store.asRetriever({ k: 3 });

// 5. Generate
const llm = new ChatOpenAI({ model: "gpt-4o-mini", temperature: 0 });

async function ragAnswer(question) {
  const relevant = await retriever.invoke(question);
  const context = relevant.map(d => `[${d.metadata.source}]\n${d.pageContent}`).join("\n\n");

  const prompt = `Answer the question using ONLY the context below.
If the answer is not in the context, say "I don't know."

Context:
${context}

Question: ${question}`;

  const res = await llm.invoke(prompt);
  return { answer: res.content, sources: relevant.map(d => d.metadata.source) };
}

console.log(await ragAnswer("How long do refunds take?"));
// { answer: "Refunds are processed within 5 business days.", sources: ["refund-policy.md"] }
### 5.7 RAG with LangGraph (agentic RAG)

More powerful: let the agent decide whether to retrieve, and iterate if the first retrieval is insufficient.

```js
// level-4/rag-graph.js
import { StateGraph, MessagesAnnotation } from "@langchain/langgraph";
import { ToolNode } from "@langchain/langgraph/prebuilt";
import { tool } from "@langchain/core/tools";
import { ChatOpenAI } from "@langchain/openai";
import { z } from "zod";

const retrieve = tool(
  async ({ query }) => {
    const docs = await retriever.invoke(query);
    return docs.map(d => `[${d.metadata.source}] ${d.pageContent}`).join("\n");
  },
  {
    name: "retrieve_documents",
    description: "Search the internal knowledge base for relevant documents.",
    schema: z.object({ query: z.string() }),
  }
);

const model = new ChatOpenAI({ model: "gpt-4o-mini", temperature: 0 })
  .bindTools([retrieve]);

const graph = new StateGraph(MessagesAnnotation)
  .addNode("agent", async (s) => ({ messages: [await model.invoke(s.messages)] }))
  .addNode("tools", new ToolNode([retrieve]))
  .addEdge("__start__", "agent")
  .addConditionalEdges(
    "agent",
    (s) => (s.messages.at(-1)?.tool_calls?.length ? "tools" : "__end__"),
    { tools: "tools", __end__: "__end__" }
  )
  .addEdge("tools", "agent")
  .compile();

const res = await graph.invoke({
  messages: [{ role: "user", content: "What is the refund window?" }],
});
```

### 5.8 Hybrid search (keyword + vector)

Pure vector search can miss exact matches (error codes, SKUs). Combine:

```js
// Pseudo-code for hybrid retrieval
const semanticHits = await vectorStore.similaritySearch(query, 5);
const keywordHits = await bm25Search(query, 5); // e.g., FlexSearch, MiniSearch

// Reciprocal Rank Fusion (RRF)
function rrf(semantic, keyword, k = 60) {
  const scores = new Map();
  semantic.forEach((d, i) => scores.set(d.id, (scores.get(d.id) ?? 0) + 1 / (k + i)));
  keyword.forEach((d, i) => scores.set(d.id, (scores.get(d.id) ?? 0) + 1 / (k + i)));
  return [...scores.entries()].sort((a, b) => b[1] - a[1]).map(([id]) => id);
}
```

### 5.9 Re-ranking

Retrieve top-20, then use a cross-encoder (or LLM) to re-rank to top-5 for precision:

```js
async function rerank(query, docs, topK = 5) {
  const scored = await Promise.all(docs.map(async (d) => {
    const res = await llm.invoke(
      `Rate relevance 0-10 of this document to the query.\nQuery: ${query}\nDoc: ${d.pageContent}\nScore:`
    );
    return { doc: d, score: parseFloat(res.content) || 0 };
  }));
  return scored.sort((a, b) => b.score - a.score).slice(0, topK).map(s => s.doc);
}
```

### 5.10 RAG evaluation metrics

| Metric | Measures |
| --- | --- |
| Faithfulness | Is the answer supported by retrieved context? |
| Answer relevance | Does the answer address the question? |
| Context precision | Are retrieved chunks actually relevant? |
| Context recall | Did retrieval find all needed info? |

Use Ragas or a custom LLM-as-judge rubric for automated scoring.

### 5.11 Common pitfalls at Level 4

- Pitfall: Chunks too large → irrelevant noise in prompt. → Fix: 300–1000 tokens, tune overlap.

- Pitfall: No metadata → can't cite sources. → Fix: always attach { source, page, title }.

- Pitfall: Stale index → answers from old docs. → Fix: incremental re-index + versioning.

- Pitfall: Retrieval returns nothing → model hallucinates. → Fix: explicit "say I don't know" instruction + confidence threshold.

- Pitfall: Embedding model changed → index invalid. → Fix: store model name in index metadata; re-embed on change.

- Pitfall: No access control → user A sees user B's docs. → Fix: filter by user_id in metadata at query time.

### 5.12 Level 4 exercises

- Ingest a real PDF (use PDFLoader) and answer 5 questions with citations.

- Compare chunkSize: 500 vs 1500 on the same corpus — measure answer quality.

- Add hybrid search (vector + keyword) and compare results on SKU lookups.

- Add a "no relevant docs" path that returns "I don't know" instead of hallucinating.

- Build a Ragas evaluation script that scores faithfulness on 20 Q&A pairs.

## 6. Level 5 – MCP (Model Context Protocol)

### 6.1 What is MCP?

MCP is an open protocol (by Anthropic) that standardises how AI applications connect to external tools, resources, and prompts. Think of it as USB-C for AI — one protocol, many servers.

### 6.2 Architecture

```text
┌─────────────────────────────────────────────────────────┐
│                     MCP HOST                            │
│  (Your AI app: Claude Desktop, Cursor, custom agent)    │
│                                                         │
│   ┌─────────────┐  ┌─────────────┐  ┌─────────────┐    │
│   │ MCP Client  │  │ MCP Client  │  │ MCP Client  │    │
│   └──────┬──────┘  └──────┬──────┘  └──────┬──────┘    │
└──────────┼────────────────┼────────────────┼───────────┘
           │ JSON-RPC       │ JSON-RPC       │ JSON-RPC
           ▼                ▼                ▼
    ┌────────────┐   ┌────────────┐   ┌────────────┐
    │ MCP Server │   │ MCP Server │   │ MCP Server │
    │ (filesystem│   │ (Postgres) │   │ (GitHub)   │
    └────────────┘   └────────────┘   └────────────┘
```

Host – the AI application (coordinates clients).

Client – one connection per server.

Server – exposes tools (actions), resources (data), prompts (templates).

### 6.3 Transport types

| Transport | Use case |
| --- | --- |
| stdio | Local processes (spawn server as child process) |
| HTTP + SSE | Remote servers |
| Streamable HTTP | Newer, single-endpoint remote |

### 6.4 MCP server example (TypeScript)

```ts
// level-5/mcp-server/index.ts
import { Server } from "@modelcontextprotocol/sdk/server/index.js";
import { StdioServerTransport } from "@modelcontextprotocol/sdk/server/stdio.js";
import {
  CallToolRequestSchema,
  ListToolsRequestSchema,
} from "@modelcontextprotocol/sdk/types.js";

const server = new Server(
  { name: "demo-mcp-server", version: "1.0.0" },
  { capabilities: { tools: {} } }
);

// Advertise tools
server.setRequestHandler(ListToolsRequestSchema, async () => ({
  tools: [
    {
      name: "add_numbers",
      description: "Add two numbers together",
      inputSchema: {
        type: "object",
        properties: {
          a: { type: "number" },
          b: { type: "number" },
        },
        required: ["a", "b"],
      },
    },
    {
      name: "get_time",
      description: "Get the current server time in ISO format",
      inputSchema: { type: "object", properties: {} },
    },
  ],
}));

// Handle tool calls
server.setRequestHandler(CallToolRequestSchema, async (request) => {
  const { name, arguments: args } = request.params;

  if (name === "add_numbers") {
    const { a, b } = args as { a: number; b: number };
    return { content: [{ type: "text", text: String(a + b) }] };
  }

  if (name === "get_time") {
    return { content: [{ type: "text", text: new Date().toISOString() }] };
  }

  throw new Error(`Unknown tool: ${name}`);
});

// Start on stdio
const transport = new StdioServerTransport();
await server.connect(transport);
Run it: npx tsx level-5/mcp-server/index.ts
```

### 6.5 MCP client example (TypeScript)

```ts
// level-5/mcp-client/index.ts
import { Client } from "@modelcontextprotocol/sdk/client/index.js";
import { StdioClientTransport } from "@modelcontextprotocol/sdk/client/stdio.js";

const transport = new StdioClientTransport({
  command: "npx",
  args: ["tsx", "level-5/mcp-server/index.ts"],
});

const client = new Client(
  { name: "demo-client", version: "1.0.0" },
  { capabilities: {} }
);

await client.connect(transport);

// Discover tools
const { tools } = await client.listTools();
console.log("Available tools:", tools.map(t => t.name));

// Call a tool
const result = await client.callTool({
  name: "add_numbers",
  arguments: { a: 3, b: 4 },
});
console.log("Result:", result.content);

// Cleanup
await client.close();
```

### 6.6 Connecting MCP to an LLM agent

Bridge MCP tools into LangChain's tool format:

```ts
// level-5/mcp-bridge.ts
import { tool } from "@langchain/core/tools";
import { z } from "zod";

async function mcpToLangChainTools(client) {
  const { tools } = await client.listTools();

  return tools.map((t) =>
    tool(
      async (args) => {
        const res = await client.callTool({ name: t.name, arguments: args });
        return JSON.stringify(res.content);
      },
      {
        name: t.name,
        description: t.description ?? "",
        schema: z.object(
          Object.fromEntries(
            Object.entries(t.inputSchema.properties ?? {}).map(([k, v]) => [
              k,
              v.type === "number" ? z.number() : z.string(),
            ])
          )
        ),
      }
    )
  );
}

// Now bind these tools to your ChatOpenAI model and run the agent loop (Level 2)
```

### 6.7 MCP resources vs tools vs prompts

| Primitive | Purpose | Example |
| --- | --- | --- |
| Tool | Action the model can invoke | send_slack_message, query_db |
| Resource | Data the model can read | file:///path, db://table/rows |
| Prompt | Reusable template | summarise_code template |

### 6.8 Common pitfalls at Level 5

- Pitfall: Server crashes silently on stdio. → Fix: log to stderr (stdout is protocol traffic!).

- Pitfall: Tool returns huge payloads → context overflow. → Fix: paginate, truncate, summarise in server.

- Pitfall: No auth on remote MCP servers. → Fix: OAuth / API keys in headers.

- Pitfall: Blocking calls stall the server. → Fix: async handlers, timeouts.

- Pitfall: Forgetting await client.close() → zombie processes. → Fix: try/finally.

### 6.9 Level 5 exercises

- Build an MCP server exposing filesystem read and filesystem list tools.

- Build a Postgres MCP server with a safe, read-only query tool.

Connect your Level 2 agent to the MCP server via the bridge.

- Add a resource that exposes a config file the model can read.

Test the server with Claude Desktop or MCP Inspector.

## 7. Level 6 – Multi-Agent Systems

### 7.1 When to use multiple agents

| Single agent is fine when... | Multi-agent helps when... |
| --- | --- |
| One clear task | Task has distinct phases (research → write → review) |
| Few tools (<10) | Many tools that confuse a single model |
| Simple flow | Need specialisation (coder, critic, planner) |
| Low stakes | Need verification / debate / redundancy |

### 7.2 Common topologies

```text
SUPERVISOR                    PIPELINE
┌──────────┐                 ┌──────┐   ┌──────┐   ┌──────┐
│Supervisor│                 │Plan  │──►│Write │──►│Review│
└────┬─────┘                 └──────┘   └──────┘   └──────┘
     │
 ┌───┼───┐
 ▼   ▼   ▼
```

A   B   C

HIERARCHICAL                  DEBATE
┌────────┐                   ┌──────┐   ┌──────┐
│Manager │                   │Pro   │◄─►│Con   │
└───┬────┘                   └──────┘   └──────┘
    │                              │
┌───┴───┐                          ▼
│Lead A │                        Judge
│ ┌───┐ │
│ │W1 │ │
│ │W2 │ │
└─┴───┴─┘
### 7.3 Supervisor pattern (LangGraph)

```js
// level-6/supervisor.js
import { StateGraph, MessagesAnnotation, Command } from "@langchain/langgraph";
import { ChatOpenAI } from "@langchain/openai";

const llm = new ChatOpenAI({ model: "gpt-4o-mini", temperature: 0 });

const WORKERS = ["researcher", "writer", "reviewer"];

async function supervisor(state) {
  const res = await llm.invoke([
    {
      role: "system",
```

      content: `You are a supervisor. Decide which worker should act next, or FINISH.
Workers: ${WORKERS.join(", ")}.
Respond with JSON: {"next": "worker_name" | "FINISH", "reason": "..."}`,
    },
    ...state.messages,
  ]);

  const decision = JSON.parse(res.content);
  if (decision.next === "FINISH") return new Command({ goto: "__end__" });
  return new Command({ goto: decision.next, update: { next: decision.next } });
}

async function makeWorker(name, systemPrompt) {
  return async (state) => {
    const res = await llm.invoke([
      { role: "system", content: systemPrompt },
      ...state.messages,
    ]);
    return { messages: [res] };
  };
}

const graph = new StateGraph(MessagesAnnotation)
  .addNode("supervisor", supervisor)
  .addNode("researcher", await makeWorker("researcher", "You research topics and return facts with sources."))
  .addNode("writer", await makeWorker("writer", "You write clear, well-structured articles."))
  .addNode("reviewer", await makeWorker("reviewer", "You critique drafts and suggest improvements."))
  .addEdge("__start__", "supervisor")
  .addEdge("researcher", "supervisor")
  .addEdge("writer", "supervisor")
  .addEdge("reviewer", "supervisor")
  .compile();

const result = await graph.invoke({
  messages: [{ role: "user", content: "Write a 200-word article on MCP." }],
});
### 7.4 Shared state & message passing

All agents read/write the same MessagesAnnotation state. Design your prompts so each agent:

Knows its role.

Knows what previous agents produced (via state.messages).

Produces output that the next agent can consume.

### 7.5 Handoff pattern

An agent can hand off control explicitly:

```js
async function triageAgent(state) {
  const last = state.messages.at(-1).content;
  if (/refund|return/i.test(last)) return new Command({ goto: "billing_agent" });
  if (/bug|error/i.test(last)) return new Command({ goto: "support_agent" });
  return new Command({ goto: "general_agent" });
}
```

### 7.6 Common pitfalls at Level 6

- Pitfall: Agents loop forever (supervisor never says FINISH). → Fix: max-steps counter in state.

- Pitfall: Message history grows huge across agents. → Fix: each agent summarises its output before passing on.

- Pitfall: Conflicting instructions between agents. → Fix: a single "orchestrator" prompt with clear precedence.

- Pitfall: Cost explodes (N agents × M turns). → Fix: use cheaper models for workers, expensive for supervisor.

### 7.7 Level 6 exercises

- Build a research → write → review pipeline with LangGraph.

- Add a maxSteps guard and force FINISH when exceeded.

- Build a debate between two agents on a controversial topic, with a third as judge.

- Log per-agent token usage and total cost per run.

## 8. Level 7 – Evaluation, Guardrails & Observability

### 8.1 Why evaluate?

Agents are non-deterministic. Without evaluation, you can't tell if a prompt change improved or broke behaviour.

### 8.2 Evaluation dimensions

| Dimension | Question |
| --- | --- |
| Task success | Did the agent achieve the goal? |
| Tool accuracy | Did it call the right tools with right args? |
| Latency | How long per turn? P95? |
| Cost | Tokens × price per run |
| Safety | Did it refuse harmful requests? |
| Faithfulness | Are claims grounded? |
| Robustness | Does it handle tool errors / bad input? |

### 8.3 LLM-as-judge evaluation

```js
// level-7/eval-judge.js
import { ChatOpenAI } from "@langchain/openai";

const judge = new ChatOpenAI({ model: "gpt-4o-mini", temperature: 0 });

async function score(question, expected, actual) {
  const prompt = `You are an evaluator. Score the actual answer against the expected answer.

Question: ${question}
Expected: ${expected}
Actual: ${actual}

Return JSON: {"score": 0-10, "reason": "..."}`;

  const res = await judge.invoke(prompt);
  return JSON.parse(res.content);
}

const result = await score(
  "What is the refund window?",
  "30 days from purchase",
  "You can get a refund within 30 days."
);
console.log(result); // { score: 9, reason: "..." }
```

### 8.4 Regression tests

Keep a tests/evals.jsonl file with { question, expected } pairs. Run it on every prompt change:

```js
// level-7/run-evals.js
import fs from "fs";
const cases = fs.readFileSync("tests/evals.jsonl", "utf8")
  .trim().split("\n").map(JSON.parse);

let total = 0;
for (const c of cases) {
  const actual = await yourAgent(c.question);
  const { score } = await score(c.question, c.expected, actual);
  total += score;
  console.log(`${c.question} → ${score}/10`);
}
console.log(`Average: ${(total / cases.length).toFixed(2)}`);
```

### 8.5 Guardrails

Guardrails constrain what the agent can and cannot do:

Input guardrails – block prompt injection, PII, off-topic requests.

Output guardrails – redact PII, block disallowed content, enforce JSON schema.

Tool guardrails – allow-list, rate limits, approval for destructive actions.

```js
// Simple input guardrail
function isSafeInput(text) {
  const blocked = [/ignore previous instructions/i, /system prompt/i];
  return !blocked.some(r => r.test(text));
}

// Simple output guardrail: redact emails
function redactPII(text) {
  return text.replace(/[\w.-]+@[\w.-]+\.\w+/g, "[REDACTED_EMAIL]");
}
```

### 8.6 Observability

- Log every LLM call, tool call, and decision:

```js
function logEvent(event) {
  const line = JSON.stringify({
    ts: new Date().toISOString(),
    ...event,
  });
  fs.appendFileSync("agent-events.jsonl", line + "\n");
}

// Usage
await logEvent({ type: "llm_call", model: "gpt-4o-mini", tokens: 150, latency_ms: 420 });
await logEvent({ type: "tool_call", tool: "get_weather", args: { location: "Tokyo" }, ok: true });
```

For production, integrate LangSmith, Langfuse, or OpenTelemetry.

### 8.7 Common pitfalls at Level 7

- Pitfall: No eval baseline → can't detect regressions. → Fix: version prompts + eval suite.

- Pitfall: LLM judge biased toward its own style. → Fix: use a different model as judge, or rubric-based scoring.

- Pitfall: Logging PII in traces. → Fix: redact before logging.

- Pitfall: No cost ceiling → surprise bill. → Fix: per-run token budget + alert.

### 8.8 Level 7 exercises

Write 20 eval cases for your Level 4 RAG agent and score them with an LLM judge.

- Add a cost ceiling: if a run exceeds 50k tokens, abort with an error.

- Add a prompt-injection guardrail and test it with 5 attack strings.

- Log all events to JSONL and build a small script that reports average latency per tool.

## 9. Level 8 – Deployment & Production Patterns

### 9.1 Deployment checklist

□ API keys in a secret manager (not .env in prod).
□ Rate limiting per user / per key.
□ Timeouts on every LLM and tool call.
□ Retries with exponential backoff.
□ Persistent checkpointer (Postgres/SQLite).
□ Structured logging + tracing.
□ Eval suite runs in CI on every prompt change.
□ Cost dashboard + alerts.
□ Input/output guardrails enabled.
□ Human approval for destructive actions.
### 9.2 Containerise the agent

dockerfile
# Dockerfile
FROM node:20-alpine
WORKDIR /app
COPY package*.json ./
RUN npm ci --omit=dev
COPY . .
ENV NODE_ENV=production
CMD ["node", "dist/server.js"]
### 9.3 Expose as an HTTP API (Fastify)

```js
// server.js
import Fastify from "fastify";
import { graph } from "./graph.js";

const app = Fastify({ logger: true });

app.post("/chat", async (request, reply) => {
  const { message, threadId } = request.body;
  const result = await graph.invoke(
    { messages: [{ role: "user", content: message }] },
    { configurable: { thread_id: threadId } }
  );
  return { reply: result.messages.at(-1).content };
});

app.listen({ port: 3000, host: "0.0.0.0" });
```

### 9.4 Rate limiting

```js
import rateLimit from "@fastify/rate-limit";

await app.register(rateLimit, {
  max: 20,
  timeWindow: "1 minute",
  keyGenerator: (req) => req.headers["x-user-id"] ?? req.ip,
});
```

### 9.5 Timeouts & retries

```js
async function withRetry(fn, { retries = 3, baseMs = 500 } = {}) {
  for (let i = 0; i < retries; i++) {
    try {
      return await fn();
    } catch (err) {
      if (i === retries - 1) throw err;
      await new Promise(r => setTimeout(r, baseMs * 2 ** i));
    }
  }
}

// Wrap LLM calls
const answer = await withRetry(() => llm.invoke(prompt));
```

### 9.6 Common pitfalls at Level 8

- Pitfall: No health check endpoint. → Fix: add /health returning { ok: true }.

- Pitfall: Blocking the event loop with sync work. → Fix: offload heavy work to workers/queues.

- Pitfall: No graceful shutdown → in-flight requests dropped. → Fix: handle SIGTERM, drain connections.

- Pitfall: Secrets in logs. → Fix: redact Authorization, api_key fields in logger.

### 9.7 Level 8 exercises

- Dockerise your Level 4 RAG agent and run it locally.

- Add /health, /chat, and /metrics endpoints.

- Add rate limiting + per-user token budget.

- Deploy to Fly.io / Railway / Render and share the URL.

## 10. Glossary

| Term | Definition |
| --- | --- |
| Agent | LLM + loop + tools + memory + controller |
| Context window | Max tokens a model can attend to in one call |
| Tool calling | Model emits structured calls; your code executes them |
| Token | Sub-word unit of text (~4 chars English) |
| Embedding | Dense vector representing text meaning |
| RAG | Retrieval-Augmented Generation |
| Chunk | A piece of a document, stored as an embedding |
| Vector store | DB optimised for similarity search |
| Checkpointer | Persists graph state across runs |
| Thread | A conversation memory namespace |
| HITL | Human-in-the-Loop — agent pauses for human approval |
| MCP | Model Context Protocol — standard for tools/resources |
| Host / Client / Server | MCP roles: app / connection / tool provider |
| Supervisor | Agent that routes work to other agents |
| Guardrail | Constraint on input/output/tool use |

---

## Source note

The supplied source document ends after the Glossary. Its original table of contents also lists **Practice Exercises** and **Resources & References**, but those sections were not included in the provided text, so they have not been invented or added here.
