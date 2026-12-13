"""Optional structured LLM adapter. No API key means explicit offline mode."""
import os
from .tools import validate_tool_call

class Dispatcher:
    def __init__(self, tools): self.tools=tools; self.mode='offline'
    def invoke(self, text):
        key=os.getenv('GOOGLE_API_KEY')
        if not key:
            return {'mode':'offline','request':text,'selected_tool':None,'validation':{'valid':False,'error':'GOOGLE_API_KEY is not configured'}}
        try:
            from langchain_google_genai import ChatGoogleGenerativeAI
            llm=ChatGoogleGenerativeAI(model=os.getenv('LLM_MODEL','gemini-2.5-flash'),google_api_key=key,temperature=0)
            response=llm.invoke(text)
            return {'mode':'llm','request':text,'response':response.content,'validation':'tool execution requires an explicit structured tool call'}
        except Exception as exc:
            return {'mode':'llm_error','request':text,'validation':{'valid':False,'error':str(exc)}}
