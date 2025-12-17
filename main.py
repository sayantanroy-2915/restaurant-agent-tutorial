from langchain_ollama.llms import OllamaLLM
from langchain_core.prompts import ChatPromptTemplate
from libs.test_color import Color
from vector import retrieve_reviews

model = OllamaLLM(model="llama3.2")

template = """
		You are expert in answering questions about a pizza restaurant
		Here are some relevant reviews: {reviews}
		Here is the question to answer:{question}
	"""

prompt = ChatPromptTemplate.from_template(template)

chain = prompt | model

while True:
	question = input(f"{Color.MAGENTA}{Color.BOLD}User: {Color.RESET}{Color.GREEN}")
	if question in ["/bye","/q","/quit"]:
		break
	reviews = retrieve_reviews(question=question)
	result = chain.invoke({"reviews":reviews, "question":question})
	print(f"{Color.MAGENTA}{Color.BOLD}AI: {Color.RESET}{Color.YELLOW}{result}{Color.RESET}")