from __future__ import annotations

import os
from pathlib import Path
from dotenv import load_dotenv

from chatbot.function_registry import APPROVED_FUNCTIONS
from chatbot import tools

ROOT = Path(__file__).resolve().parents[1]
load_dotenv(ROOT / ".env")


class ChatEngine:
    def __init__(self):
        self.history = []
        self.execution_log = []
        self.last_tool_names = []

    def build_gemini_history(self, types_module) -> list:
        contents = []
        for message in self.history[-10:]:
            role = "model" if message["role"] == "assistant" else "user"
            contents.append(
                types_module.Content(
                    role=role,
                    parts=[types_module.Part(text=message["content"])],
                )
            )
        return contents

    @staticmethod
    def format_result(tool: str | None, result: dict) -> str:
        if tool == "analyze_profit":
            profit = result.get("total_profit", 0)
            sales = sum(result.get("category_profit", {}).values()) if result.get("category_profit") else 0
            margin = result.get("profit_margin", 0)
            loss_rows = result.get("loss_making_rows", 0)
            categories = result.get("category_profit", {})
            top_category = max(categories, key=categories.get) if categories else "N/A"
            return (
                f"Total profit is ${profit:,.2f}, with a profit margin of {margin:.2%}. "
                f"There are {loss_rows:,} loss-making orders. "
                f"The strongest profit category is {top_category}."
            )
        if tool == "analyze_sales":
            total = result.get("total_sales", 0)
            average = result.get("average_order_value", 0)
            rows = result.get("row_count", 0)
            regions = result.get("regional_sales", {})
            top_region = max(regions, key=regions.get) if regions else "N/A"
            categories = result.get("top_categories", {})
            top_category = max(categories, key=categories.get) if categories else "N/A"
            return (
                f"Total sales are ${total:,.2f} across {rows:,} orders, "
                f"with an average order value of ${average:,.2f}. "
                f"The leading region is {top_region} and the leading category is {top_category}."
            )
        if tool == "analyze_churn":
            total = result.get("total_customers", 0)
            rate = result.get("churn_rate", 0)
            counts = result.get("churn_counts", {})
            churned = sum(int(value) for key, value in counts.items() if str(key) not in ("0", "No"))
            return (
                f"The dataset contains {total:,} customers, with a churn rate of {rate:.2%}. "
                f"Approximately {churned:,} customers are classified as churned."
            )
        if tool == "compare_regions":
            regions = result.get("regional_sales", {})
            if not regions:
                return "Regional sales data is unavailable."
            ranked = sorted(regions.items(), key=lambda item: item[1], reverse=True)
            top_region, top_sales = ranked[0]
            summary = ", ".join(f"{name}: ${value:,.2f}" for name, value in ranked)
            return f"The top-selling region is {top_region} at ${top_sales:,.2f}. Regional sales: {summary}."
        if tool == "segment_customers":
            segments = result.get("segments", {})
            if not segments:
                return "Customer segment data is unavailable."
            parts = []
            for name, values in segments.items():
                parts.append(
                    f"segment {name}: {values.get('customers', 0):,.0f} customers"
                )
            return "Customer segmentation found " + "; ".join(parts) + "."
        if tool == "get_dataset_summary":
            return (
                f"The dataset has {result.get('rows', 0):,} rows and "
                f"{len(result.get('columns', [])):,} columns."
            )
        if tool == "generate_business_report":
            sales = result.get("sales", {})
            profit = result.get("profit", {})
            customers = result.get("customers", {})
            parts = []
            if sales.get("status") == "ok":
                parts.append(f"Sales total ${sales.get('total_sales', 0):,.2f}")
            if profit.get("status") == "ok":
                parts.append(
                    f"profit is ${profit.get('total_profit', 0):,.2f} "
                    f"({profit.get('profit_margin', 0):.2%} margin)"
                )
            if customers.get("status") == "ok":
                parts.append(
                    f"customer churn is {customers.get('churn_rate', 0):.2%}"
                )
            return "Business summary: " + ", ".join(parts) + "." if parts else "The business report is available."
        return "The approved analysis completed successfully."

    @classmethod
    def format_results(cls, results: list[tuple[str, dict]]) -> str:
        if not results:
            return "I could not find an approved analysis for that request."
        answers = [cls.format_result(tool, result) for tool, result in results]
        if len(answers) == 1:
            return answers[0]
        return "Here is the combined analysis:\n\n" + "\n\n".join(
            f"- {answer}" for answer in answers
        )

    @staticmethod
    def select_fallback_tools(message: str) -> list[str]:
        text = message.lower()
        tools = []
        if any(word in text for word in ("churn", "customer retention")):
            tools.append("analyze_churn")
        if any(word in text for word in ("profit", "margin", "loss")):
            tools.append("analyze_profit")
        if any(word in text for word in ("region", "regional")):
            tools.append("compare_regions")
        if any(word in text for word in ("segment", "clustering")):
            tools.append("segment_customers")
        if any(word in text for word in ("sales", "revenue", "order")):
            tools.append("analyze_sales")
        if "dataset" in text or "summary" in text:
            tools.append("get_dataset_summary")
        if any(word in text for word in ("business report", "full report", "tổng quan", "bao cao", "báo cáo")):
            tools.append("generate_business_report")
        return list(dict.fromkeys(tools))

    def execute_approved_tool(self, name: str, arguments: dict | None = None) -> dict:
        arguments = arguments or {}
        if name not in APPROVED_FUNCTIONS:
            raise PermissionError("Function is not approved")
        allowed_arguments = {"dataset"}
        if set(arguments) - allowed_arguments:
            raise ValueError("Unexpected function arguments")
        if name == "get_dataset_summary":
            result = tools.get_dataset_summary(arguments.get("dataset", "data/SampleSuperstore.csv"))
        elif name == "analyze_sales":
            result = tools.analyze_sales()
        elif name == "analyze_profit":
            result = tools.analyze_profit()
        elif name == "analyze_customers":
            result = tools.analyze_customers()
        elif name == "predict_sales":
            result = tools.predict_sales()
        elif name == "classify_customer":
            result = tools.classify_customer()
        elif name == "analyze_churn":
            result = tools.analyze_churn()
        elif name == "segment_customers":
            result = tools.segment_customers()
        elif name == "compare_regions":
            result = tools.compare_regions()
        elif name == "generate_business_report":
            result = tools.generate_business_report()
        else:
            raise PermissionError("Function is not implemented")
        self.execution_log.append({"function": name, "arguments": arguments, "status": "ok"})
        self.last_tool_names = list(dict.fromkeys(self.last_tool_names + [name]))
        return result

    def answer(self, message: str) -> dict:
        validation = None
        try:
            from chatbot.gemini_client import validate_model
            validation = validate_model()
            if validation["status"] == "online":
                online = self._answer_with_native_tools(message)
                if online:
                    return online
        except Exception as exc:
            validation = {"status": "error", "detail": str(exc)}

        selected_tools = self.select_fallback_tools(message)
        if not selected_tools:
            followup_markers = (
                "ý tôi", "ý anh", "ý em", "của nó", "cái đó",
                "đó", "nó", "tiếp tục", "thêm", "chi tiết", "so sánh",
            )
            text = message.lower()
            if self.last_tool_names and any(marker in text for marker in followup_markers):
                selected_tools = self.last_tool_names[-3:]
            else:
                answer = (
                    "I can help with sales, profit, customer churn, regions, "
                    "segments, or a business report."
                )
                self.history.append({"role": "user", "content": message})
                self.history.append({"role": "assistant", "content": answer})
                return {
                    "tool": None,
                    "result": {"answer": answer},
                    "answer": answer,
                    "mode": "Offline analytics fallback",
                    "gemini": validation,
                }
        combined_results = [
            (tool, self.execute_approved_tool(tool))
            for tool in selected_tools
        ]
        primary_result = combined_results[0][1] if combined_results else {}
        primary_tool = combined_results[0][0] if combined_results else None
        answer = self.format_results(combined_results)
        self.history.append({"role": "user", "content": message})
        self.history.append({"role": "assistant", "content": answer})
        return {
            "tool": selected_tools if len(selected_tools) > 1 else primary_tool,
            "result": primary_result if len(combined_results) == 1 else combined_results,
            "answer": answer,
            "mode": "Offline analytics fallback",
            "gemini": validation,
        }

    def _answer_with_native_tools(self, message: str) -> dict | None:
        from google import genai
        from google.genai import types

        declarations = [
            types.FunctionDeclaration(name=name, description=name.replace("_", " "), parameters=types.Schema(
                type="OBJECT",
                properties={
                    "dataset": types.Schema(type="STRING", description="Approved project-relative dataset path")
                },
                required=[],
            ))
            for name in sorted(APPROVED_FUNCTIONS)
        ]
        client = genai.Client(api_key=os.getenv("GEMINI_API_KEY"))
        model = os.getenv("GEMINI_MODEL", "")
        contents = self.build_gemini_history(types)
        contents.append(types.Content(role="user", parts=[types.Part(text=message)]))
        response = client.models.generate_content(
            model=model,
            contents=contents,
            config=types.GenerateContentConfig(
                tools=[types.Tool(function_declarations=declarations)],
                automatic_function_calling=types.AutomaticFunctionCallingConfig(disable=True),
                system_instruction=(
                    "You are the assistant for the ManagerAI business intelligence app. "
                    "Answer questions unrelated to the app's datasets or models directly and briefly. "
                    "Use the conversation history to resolve pronouns, previous locations, previous topics, "
                    "and follow-up requests. Do not assume that a follow-up is a new unrelated question. "
                    "Do not call a business tool unless the user is asking for sales, profit, customers, "
                    "churn, regions, segments, datasets, predictions, or a business report. "
                    "When one request mentions multiple topics, call each relevant approved tool."
                ),
            ),
        )
        calls = getattr(response, "function_calls", None)
        if not calls:
            answer = getattr(response, "text", "") or ""
            if not answer.strip():
                answer = "I could not generate a response. Please try again."
            self.history.append({"role": "user", "content": message})
            self.history.append({"role": "assistant", "content": answer})
            return {
                "tool": None,
                "result": {"answer": answer},
                "answer": answer,
                "mode": "Gemini online",
                "gemini": {"status": "online", "model": model},
            }
        combined_results = []
        tool_responses = []
        seen_tools = set()
        for tool_call in calls:
            name = tool_call.name
            if name not in APPROVED_FUNCTIONS or name in seen_tools:
                continue
            seen_tools.add(name)
            arguments = dict(tool_call.args or {})
            result = self.execute_approved_tool(name, arguments)
            combined_results.append((name, result))
            tool_responses.append(
                types.Part.from_function_response(name=name, response={"result": result})
            )
        if not tool_responses:
            answer = "I could not run an approved analysis for that request."
            self.history.append({"role": "user", "content": message})
            self.history.append({"role": "assistant", "content": answer})
            return {
                "tool": None,
                "result": {"answer": answer},
                "answer": answer,
                "mode": "Gemini native function calling",
                "gemini": {"status": "online", "model": model},
            }
        contents.append(types.Content(role="tool", parts=tool_responses))
        final = client.models.generate_content(
            model=model,
            contents=contents,
            config=types.GenerateContentConfig(
                system_instruction=(
                    "Use the supplied tool results to answer in clear, concise business language. "
                    "Do not dump JSON or raw dictionaries. "
                    "Address every requested topic in one consistent response."
                ),
            ),
        )
        final_answer = getattr(final, "text", "") or ""
        if not final_answer.strip():
            final_answer = self.format_results(combined_results)
        names = [name for name, _ in combined_results]
        self.history.append({"role": "user", "content": message})
        self.history.append({"role": "assistant", "content": final_answer})
        return {
            "tool": names if len(names) > 1 else names[0],
            "result": combined_results[0][1] if len(combined_results) == 1 else combined_results,
            "answer": final_answer,
            "mode": "Gemini native function calling",
            "gemini": {"status": "online", "model": model},
        }
