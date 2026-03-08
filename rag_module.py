import requests
import datetime
import wikipedia


class RAGSystem:

    def __init__(self):

        self.api_key = "gsk_xxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxx"

        if "gsk_" in self.api_key:
            print("[RAG] System Initialized (LLM Mode).")
            self.use_llm = True
        else:
            print("[RAG] No API Key found. Using Wikipedia Fallback.")
            self.use_llm = False


    def generate_response(self, query):

        query_lower = query.lower().strip()

        if "time" in query_lower:
            now = datetime.datetime.now().strftime("%I:%M %p")
            return f"The current time is {now}."

        if "hi" in query_lower or "hello" in query_lower:
            return "Hello! How can I help you?"

        if self.use_llm:
            try:
                url = "https://api.groq.com/openai/v1/chat/completions"

                headers = {
                    "Authorization": f"Bearer {self.api_key}",
                    "Content-Type": "application/json"
                }

                payload = {
                    "model": "llama3-8b-8192",
                    "messages": [
                        {"role": "system", "content": "You are a helpful assistant. Be brief."},
                        {"role": "user", "content": query}
                    ],
                    "max_tokens": 50
                }

                response = requests.post(
                    url,
                    headers=headers,
                    json=payload,
                    timeout=5
                )

                if response.status_code == 200:
                    result = response.json()
                    return result['choices'][0]['message']['content'].strip()
                else:
                    return self.fallback_wikipedia(query)

            except:
                return self.fallback_wikipedia(query)

        return self.fallback_wikipedia(query)


    def fallback_wikipedia(self, query):

        try:
            wikipedia.set_lang("en")
            return wikipedia.summary(
                query,
                sentences=2,
                auto_suggest=True
            )

        except:
            return "I am not sure about that topic. Could you try asking something else?"