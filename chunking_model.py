import re
from transformers import AutoTokenizer
from pprint import pprint

class ChunkingModel:
    def __init__(self, model_name="intfloat/e5-base-v2"):
        try:
            self.tokenizer = AutoTokenizer.from_pretrained(model_name)
        except Exception as e:
            print(f"Error initializing chunking model '{model_name}': {e}")
            print("Falling back to default model: intfloat/e5-base-v2")
            self.tokenizer = AutoTokenizer.from_pretrained("intfloat/e5-base-v2") 

    def tokens(self, text):
        return len(self.tokenizer.encode(text))
    
    def sentence(self, text, document_name, max_size=300, overlap=70):
        # spliting text into sentences
        pattern = r'(?<=[\.\!\?])\s+'
        sentences = re.split(pattern, text)
        sentences = [s.strip() for s in sentences if s.strip()]

        result = []
        actual_size = 0
        actual_text = ""

        # chunking 
        for s in sentences:
            if actual_size > max_size:
                result.append(actual_text)
                actual_text = ""
                actual_size = 0

            actual_text += s + " "
            actual_size += self.tokens(s)

        if actual_text:
            result.append(actual_text)
        
        final_result = []

        # adding metadata to chunks
        for i, r in enumerate(result):
            temp = {}
            temp["uuid"] = f"{document_name}.{i+1}"
            temp["chunk_id"] = i+1
            temp["document_name"] = document_name
            temp["content"] = r
            final_result.append(temp)

        return final_result
 


'''
c = ChunkingModel()
text = \'''
Znajomość dwojga młodych ludzi zaczęła się w styczniu,ubiegłego roku.
Oliwia wraz z koleżankami postanowiła poszaleć na mieście. Jak to nastolatki wygłupiały się, no i postanowiły iść do pizzeri.
Tak też zrobiły. Zajęły miejsce przy stoliku. Dosiadła się do nich grupa nieznajomych chłopaków. Młodzież zaczęła rozmawiać...
Poza Oliwią i Konradem.Oni milczeli, byli wpatrzeni w
Siebie.
Oliwia dostała ważny telefon i musiała już iść.
Pożegnała się z koleżankami i nowymi kolegami.
Potem okazało sie że Oliwia zostawiła torebkę w pizzeri. Gdy tam poszła po godzinie już jej tam nie było. Torebkę wziął Konrad i zadzwonił do niej, bo dziewczyna miała dokumenty w torebce. Umówili sie na spotkanie. Potem spotkali sie jeszcze kilka razy. Po miesiącu byli parą. Chłopak któregoś dnia zajrzał do torebki dziewczyny i...Znalazł zdjęcie na którym całuje się jego ukochana z jakimś chłopakiem. Konrad nie chciał słuchać jej tłumaczeń, rozstali się. Dziewczyna była zrozpaczona, bo to była jej dawna miłość. Ukochany jej nie wierzył?.
Po jakiś dwóch tygodniach przypadkiem się spotkali , z torebki wypadł jej list z przeprosinami i prośbą żeby Konrad wrócił do niej. Dziewczyna nie miała odwagi wysłać tego listu?
Zakochany nadal w niej młodzieniec czytając bez pytania ten list dużo zrozumiał. Uściskał swoją wybrankę, powiedział jej dużo ważnych słów? zeszli się.
\'''
pprint(c.sentence(text, "pechowa_torebka", 30, 0))
'''





        
        
