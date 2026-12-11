# LangChain Customer Support Agent

## 1. Project Overview

This project demonstrates the development of a tool-enabled customer support analytics agent using LangChain, Azure Databricks, PySpark, Delta Lake, and MLflow.

The project progresses from basic LLM integration to automated agent orchestration, using existing customer churn and customer support data stored in Databricks Delta tables.

## 2. Project Objectives

- Integrate LangChain with a Databricks-hosted LLM.
- Implement reusable prompt templates and structured output.
- Define and execute business tools using LangChain.
- Understand manual and framework-managed tool calling.
- Implement iterative agent orchestration.
- Validate business results and handle exceptions.
- Monitor application execution using MLflow.

## 3. Technology Stack

| Technology | Purpose |
|---|---|
| Azure Databricks | Data and AI platform |
| Delta Lake | Business data storage |
| Unity Catalog | Data governance |
| PySpark | Business tool implementation |
| LangChain | LLM integration and agent development |
| LangGraph | Stateful agent orchestration |
| ChatOpenAI | OpenAI-compatible model interface |
| Databricks-hosted Llama 3.1 8B | LLM inference |
| Pydantic | Schema and argument validation |
| MLflow | Application tracing and observability |
| Databricks Secret Scope | Secure credential retrieval |

## 4. Project Structure

- `config.py` — Shared project configuration
- `01_langchain_llm_integration` — LLM integration and authentication
- `02_prompt_and_structured_output` — Prompt engineering and structured responses
- `03_tool_calling` — Manual tool-calling workflow
- `04_customer_support_agent` — Automated agent orchestration
- `README.md` — Project documentation

Each notebook is designed to run independently using shared configuration without relying on the execution state of another notebook.

## 5. Implementation

### Notebook 01 — LangChain LLM Integration

- Configured a Databricks-hosted LLM using ChatOpenAI.
- Retrieved authentication credentials from Databricks Secret Scope.
- Centralized model configuration in a reusable Python module.
- Validated LLM connectivity and response generation.
- Enabled MLflow tracing.

### Notebook 02 — Prompt and Structured Output

- Implemented reusable ChatPromptTemplate objects.
- Created chains using LangChain Expression Language (LCEL).
- Used StrOutputParser for text responses.
- Implemented PydanticOutputParser for structured responses.
- Used with_structured_output() with function calling.
- Validated customer support ticket category, priority, and summary.
- Compared prompt-based and function-calling-based structured output.

### Notebook 03 — Manual Tool Calling

- Defined business tools using the @tool decorator.
- Examined tool definitions and argument schemas.
- Exposed tool definitions to the LLM using bind_tools().
- Validated LLM tool selection and arguments.
- Implemented a tool registry for dynamic tool execution.
- Constructed ToolMessages and correlated tool call IDs.
- Generated final responses using actual business results.
- Implemented reusable workflow functions and exception handling.
- Identified limitations of fixed two-stage tool-calling workflows.

### Notebook 04 — Customer Support Agent

- Created an agent using LangChain create_agent().
- Examined the underlying LangGraph execution graph.
- Implemented automatic single and multiple-tool execution.
- Observed agent state and conditional routing.
- Implemented reusable application-level execution functions.
- Validated final responses and tool call correlation.
- Configured graph execution limits.
- Implemented standardized success and error responses.
- Aggregated reported token usage and execution metrics.
- Enabled unified application-level MLflow tracing.
- Performed end-to-end functional evaluation.

## 6. Business Tools

| Tool | Description |
|---|---|
| count_customer_notes | Returns the total number of customer notes |
| count_customers_by_churn_status | Returns the customer count for a specified churn status |

The churn status argument is restricted to Yes or No using schema validation.

The business tools execute read-only PySpark operations against existing Delta tables.

## 7. Agent Architecture

User Question → Application Input Validation → LangChain Agent → Model Node → Conditional Tool Execution → Updated Agent State → Final Response → Application Response Validation → Standardized Output

LangGraph manages iterative execution between the model and tools nodes until the agent reaches a termination condition or configured execution limit.

The application remains responsible for business correctness, validation, exception handling, and response formatting.

## 8. Execution Results

| Business metric | Result |
|---|---:|
| Total customer notes | 7,043 |
| Churned customers | 1,869 |
| Retained customers | 5,174 |
| Total customers | 7,043 |

### Multiple-Tool Execution Comparison

| Metric | Manual Workflow | LangChain Agent |
|---|---:|---:|
| LLM invocations | 2 | 3 |
| Tool executions | 1 | 2 |
| Reported total tokens | 1,148 | 3,147 |
| Functional result | FAIL | PASS |

The fixed two-stage manual workflow did not retrieve all required business results. The LangChain agent successfully completed the task through iterative tool execution.

This comparison reflects the tested implementations and does not imply that manual orchestration cannot support multiple tools.

## 9. Exception Handling

The application implements:

- User input validation
- Tool argument validation
- Tool call ID correlation
- Final response validation
- Graph execution limit enforcement
- Exception logging
- Standardized error responses

Execution metrics are returned as null when the application cannot reliably determine partial execution statistics.

## 10. MLflow Observability

MLflow captures:

- Application-level execution traces
- Agent and graph execution hierarchy
- Model inputs and outputs
- Tool selection and execution
- Token usage and cached input tokens
- Execution latency
- Exception types and stack traces
- Standardized application outputs

Successful and intentionally failed executions were inspected through the MLflow Trace UI.

## 11. Functional Evaluation

| Evaluation scenario | Result |
|---|---|
| Single-tool execution | PASS |
| Multiple-tool execution | PASS |
| Unsupported question handling | PASS |
| Invalid input handling | PASS |
| Graph execution limit handling | PASS |
| Execution metrics consistency | PASS |

**Total evaluation checks:** 6

**Passed:** 6

**Failed:** 0

**Functional pass rate:** 100%

These results validate the predefined evaluation scenarios rather than universal agent accuracy.

## 12. Security and Configuration

- Authentication credentials are retrieved from Databricks Secret Scope.
- Model and application settings are maintained in a shared configuration module.
- Business tools perform read-only data operations.
- Tool arguments are validated before business logic execution.
- Technical exceptions are logged while standardized error messages are returned to users.

## 13. Project Setup

Prerequisites:

- Azure Databricks workspace
- Databricks model serving access
- Existing customer support and churn Delta tables
- Configured Databricks Secret Scope
- Required Python libraries

Library versions used:

- langchain==1.5.2
- langchain-core==1.8.5
- langchain-openai==1.1.6
- langgraph==1.2.25

Configure the shared configuration module and required secrets before executing the notebooks.

## 14. Limitations and Future Enhancements

- Limited set of read-only business tools.
- No persistent conversational memory.
- No comprehensive production load testing.
- No application-level recovery of partial execution metrics.
- Functional evaluation is limited to predefined scenarios.
- Production deployment would require additional security, reliability, and monitoring controls.

Potential enhancements include custom LangGraph workflows, additional business tools, and MCP-based tool integration.

## 15. Conclusion

This project demonstrates practical LangChain integration with Azure Databricks, including structured output, tool calling, automated agent orchestration, exception handling, and MLflow observability.

It establishes the foundation for developing custom stateful agent workflows using LangGraph.

**Project Type:** Hands-on AI engineering learning and portfolio project.