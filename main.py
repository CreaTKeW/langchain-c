from dotenv import load_dotenv
from langchain_core.prompts import PromptTemplate
from langchain_google_genai import ChatGoogleGenerativeAI

load_dotenv()

def main():

    information = """
    Jarosław Ptaszkiewicz – polski przedsiębiorca i inwestor związany z regionem Dolnego Śląska. 
    Jest pomysłodawcą, twórcą oraz właścicielem Minieurolandu (Parku Miniatur) w Kłodzku, który 
    stanowi jedną z kluczowych atrakcji turystycznych Ziemi Kłodzkiej.
    Oprócz działalności w branży turystycznej i rozrywkowej, Jarosław Ptaszkiewicz od lat 90. 
    prowadzi firmę zajmującą się poligrafią i reklamą z siedzibą w Nowej Rudzie. Za swoje 
    osiągnięcia w rozwoju turystyki regionu (m.in. stworzenie arboretum i parku miniatur) jego 
    przedsiębiorstwo było nominowane do prestiżowych nagród regionalnych, takich jak „Dolnośląski 
    Klucz Sukcesu”.
    """

    summary_template = f"""
    given the information {information} about a person I want you to create:
    1. A short summary
    2. two interesting facts about them
    """

    polish_summary_template = f"""
    otrzymując informacje {information} o osobie Chcę abyś stworzył:
    1. krótki opis
    2. dwa interecujące fakty o niej"""

    summary_prompt_template = PromptTemplate(
        input_variables=['information'], template=polish_summary_template
    )

    llm = ChatGoogleGenerativeAI(model='gemini-2.5-flash',temperature=0)
    chain = summary_prompt_template | llm
    response = chain.invoke(input={"information": information})

    print(response.content)

if __name__ == "__main__":
    main()
