# ============================================================
# TEACHER — Gemini adaptive exercises
# ============================================================
import google.genai as genai
from dataclasses import dataclass, field
from typing import List, Optional
import json, re, os, random, time

@dataclass
class Exercise:
    type: str; instruction: str; instruction_en: str; reference: str
    cefr_level: str; topic: str; hints: List[str]
    instruction_ar: Optional[str] = None

@dataclass
class Feedback:
    correction: str; explanation: str
    improvement: str; encouragement: str; next_focus: str

CATEGORY_LABELS = {
    'translation': 'Translation',
    'grammar': 'Grammar',
    'conjugation': 'Conjugation',
    'spelling': 'Spelling',
    'writing': 'Writing',
}

# Every exercise carries a French and an English phrasing of the same task.
# For translation exercises only the instruction verb is translated — the
# source sentence is identical in both languages, so the English answer is
# never leaked. A few translation exercises also carry an Arabic phrasing
# (instruction_ar) written as a starting point for a future multi-source-
# language extension; it is not currently exposed in the interface, since
# coverage is partial (6 of 44 exercises).
EXERCISES = {
    'A1': [
        {'type':'spelling','instruction':'Corrigez l\'orthographe: "The childs are playing in the garden."','instruction_en':'Correct the spelling: "The childs are playing in the garden."','reference':'The children are playing in the garden.','hints':['irregular plural noun']},
        {'type':'writing','instruction':'Écrivez 2 phrases sur votre famille.','instruction_en':'Write 2 sentences about your family.','reference':'I have one brother and one sister. We live together with our parents.','hints':['family vocabulary','present simple']},
        {'type':'translation','instruction':'Traduisez: "Le chat dort sur le canapé."','instruction_en':'Translate into English: "Le chat dort sur le canapé."','instruction_ar':'ترجم إلى الإنجليزية: "Le chat dort sur le canapé."','reference':'The cat sleeps on the sofa.','hints':['cat','sleep','sofa']},
        {'type':'translation','instruction':'Traduisez: "J\'ai faim."','instruction_en':'Translate into English: "J\'ai faim."','instruction_ar':'ترجم إلى الإنجليزية: "J\'ai faim."','reference':'I am hungry.','hints':['hungry']},
        {'type':'grammar','instruction':'Corrigez: "He is a doctor, isn\'t he? Yes, he is not."','instruction_en':'Correct the following sentence: "He is a doctor, isn\'t he? Yes, he is not."','reference':'He is a doctor, isn\'t he? Yes, he is.','hints':['short answer agreement']},
        {'type':'grammar','instruction':'Complétez avec l\'article correct: "I saw ___ elephant at ___ zoo."','instruction_en':'Fill in the correct article: "I saw ___ elephant at ___ zoo."','reference':'I saw an elephant at the zoo.','hints':['articles: indefinite and definite']},
        {'type':'conjugation','instruction':'Complétez: "She ___ to school every day." (go)','instruction_en':'Fill in the blank: "She ___ to school every day." (go)','reference':'She goes to school every day.','hints':['third person singular -s ending']},
        {'type':'conjugation','instruction':'Complétez: "There ___ two books on the table." (be)','instruction_en':'Fill in the blank: "There ___ two books on the table." (be)','reference':'There are two books on the table.','hints':['subject-verb agreement with a plural subject']},
        {'type':'spelling','instruction':'Corrigez l\'orthographe: "I recieve a letter every week."','instruction_en':'Correct the spelling: "I recieve a letter every week."','reference':'I receive a letter every week.','hints':['"i before e except after c" rule']},
        {'type':'writing','instruction':'Écrivez 2 phrases pour décrire votre matinée.','instruction_en':'Write 2 sentences describing your morning routine.','reference':'I wake up at seven. I have breakfast and go to school.','hints':['present simple','daily routine']},
        {'type':'grammar','instruction':'Corrigez: "She don\'t have no money."','instruction_en':'Correct the following sentence: "She don\'t have no money."','reference':'She doesn\'t have any money.','hints':['avoid double negation']},
        {'type':'grammar','instruction':'Corrigez: "This is my sister, she work in a hospital."','instruction_en':'Correct the following sentence: "This is my sister, she work in a hospital."','reference':'This is my sister; she works in a hospital.','hints':['third person singular verb ending']},
        {'type':'conjugation','instruction':'Complétez: "He ___ a red car." (have)','instruction_en':'Fill in the blank: "He ___ a red car." (have)','reference':'He has a red car.','hints':['irregular third person form']},
        {'type':'conjugation','instruction':'Complétez: "They ___ happy today." (be)','instruction_en':'Fill in the blank: "They ___ happy today." (be)','reference':'They are happy today.','hints':['plural form of "to be"']},
        {'type':'spelling','instruction':'Corrigez l\'orthographe: "My freind is very kind."','instruction_en':'Correct the spelling: "My freind is very kind."','reference':'My friend is very kind.','hints':['"i before e" rule']},
        {'type':'spelling','instruction':'Corrigez l\'orthographe: "I have two brothers and one siter."','instruction_en':'Correct the spelling: "I have two brothers and one siter."','reference':'I have two brothers and one sister.','hints':['common vowel-order mistake']},
    ],
    'A2': [
        {'type':'spelling','instruction':'Corrigez l\'orthographe: "She recieved a beautifull gift."','instruction_en':'Correct the spelling: "She recieved a beautifull gift."','reference':'She received a beautiful gift.','hints':['"i before e" rule','check the adjective ending']},
        {'type':'writing','instruction':'Écrivez 2-3 phrases sur votre plat préféré.','instruction_en':'Write 2-3 sentences about your favourite dish.','reference':'My favourite dish is pasta with tomato sauce. I usually eat it on Sundays with my family.','hints':['favourite','food vocabulary']},
        {'type':'translation','instruction':'Traduisez: "J\'apprends l\'anglais depuis deux ans."','instruction_en':'Translate into English: "J\'apprends l\'anglais depuis deux ans."','instruction_ar':'ترجم إلى الإنجليزية: "J\'apprends l\'anglais depuis deux ans."','reference':'I have been learning English for two years.','hints':['have been learning','for two years']},
        {'type':'translation','instruction':'Traduisez: "Pouvez-vous m\'aider, s\'il vous plaît?"','instruction_en':'Translate into English: "Pouvez-vous m\'aider, s\'il vous plaît?"','reference':'Could you help me, please?','hints':['could','help','please']},
        {'type':'grammar','instruction':'Corrigez: "She don\'t like to go at school."','instruction_en':'Correct the following sentence: "She don\'t like to go at school."','reference':'She does not like to go to school.','hints':['third person negative form','preposition for attending a place']},
        {'type':'grammar','instruction':'Complétez avec la préposition correcte: "I am good ___ maths but bad ___ history."','instruction_en':'Fill in the correct prepositions: "I am good ___ maths but bad ___ history."','reference':'I am good at maths but bad at history.','hints':['preposition used with skills/subjects']},
        {'type':'conjugation','instruction':'Complétez: "If it rains, I ___ (stay) at home."','instruction_en':'Fill in the blank: "If it rains, I ___ (stay) at home."','reference':'If it rains, I will stay at home.','hints':['first conditional structure']},
        {'type':'conjugation','instruction':'Complétez: "I ___ (live) in Paris since 2020."','instruction_en':'Fill in the blank: "I ___ (live) in Paris since 2020."','reference':'I have lived in Paris since 2020.','hints':['present perfect for a state continuing since a past point']},
        {'type':'spelling','instruction':'Corrigez l\'orthographe: "This is definately the correct answer."','instruction_en':'Correct the spelling: "This is definately the correct answer."','reference':'This is definitely the correct answer.','hints':['check the adverb suffix']},
        {'type':'writing','instruction':'Écrivez 2-3 phrases pour présenter votre meilleur ami.','instruction_en':'Write 2-3 sentences introducing your best friend.','reference':'My best friend is called Sarah. She is kind and funny, and we have known each other for five years.','hints':['adjectives','present simple']},
        {'type':'grammar','instruction':'Corrigez: "He is taller than me, but I am more taller than my brother."','instruction_en':'Correct the following sentence: "He is taller than me, but I am more taller than my brother."','reference':'He is taller than me, but I am taller than my brother.','hints':['avoid double comparative']},
        {'type':'grammar','instruction':'Corrigez: "We was at the cinema yesterday."','instruction_en':'Correct the following sentence: "We was at the cinema yesterday."','reference':'We were at the cinema yesterday.','hints':['past simple of "to be" with a plural subject']},
        {'type':'conjugation','instruction':'Complétez: "She ___ spicy food." (not/like)','instruction_en':'Fill in the blank: "She ___ spicy food." (not/like)','reference':'She doesn\'t like spicy food.','hints':['negative form in present simple']},
        {'type':'conjugation','instruction':'Complétez: "Yesterday, I ___ to the market." (go)','instruction_en':'Fill in the blank: "Yesterday, I ___ to the market." (go)','reference':'Yesterday, I went to the market.','hints':['irregular past simple verb']},
        {'type':'spelling','instruction':'Corrigez l\'orthographe: "The weather is very colde today."','instruction_en':'Correct the spelling: "The weather is very colde today."','reference':'The weather is very cold today.','hints':['no silent letter needed here']},
        {'type':'spelling','instruction':'Corrigez l\'orthographe: "I recieved your mesage."','instruction_en':'Correct the spelling: "I recieved your mesage."','reference':'I received your message.','hints':['common double-letter spelling mistakes']},
    ],
    'B1': [
        {'type':'spelling','instruction':'Corrigez l\'orthographe: "Their are many oportunities in this field."','instruction_en':'Correct the spelling: "Their are many oportunities in this field."','reference':'There are many opportunities in this field.','hints':['there/their confusion','check for a double consonant']},
        {'type':'writing','instruction':'Écrivez un court paragraphe (3-4 phrases) sur un voyage mémorable.','instruction_en':'Write a short paragraph (3-4 sentences) about a memorable trip.','reference':'Last summer I travelled to Italy with my family. We visited Rome and saw many historical monuments. It was an unforgettable experience that I will always remember.','hints':['past simple','travel vocabulary']},
        {'type':'translation','instruction':'Traduisez: "Il est important de protéger l\'environnement."','instruction_en':'Translate into English: "Il est important de protéger l\'environnement."','instruction_ar':'ترجم إلى الإنجليزية: "Il est important de protéger l\'environnement."','reference':'It is important to protect the environment.','hints':['important','protect','environment']},
        {'type':'translation','instruction':'Traduisez: "La technologie transforme notre façon de communiquer."','instruction_en':'Translate into English: "La technologie transforme notre façon de communiquer."','reference':'Technology is transforming the way we communicate.','hints':['transforming','way','communicate']},
        {'type':'grammar','instruction':'Corrigez: "He have been work here since three years."','instruction_en':'Correct the following sentence: "He have been work here since three years."','reference':'He has been working here for three years.','hints':['check the verb tense and the preposition']},
        {'type':'grammar','instruction':'Complétez avec le comparatif correct: "This book is ___ (interesting) than the film."','instruction_en':'Fill in the correct comparative: "This book is ___ (interesting) than the film."','reference':'This book is more interesting than the film.','hints':['comparative form for a long adjective']},
        {'type':'conjugation','instruction':'Complétez: "By next year, she ___ (finish) her studies."','instruction_en':'Fill in the blank: "By next year, she ___ (finish) her studies."','reference':'By next year, she will have finished her studies.','hints':['future perfect tense']},
        {'type':'conjugation','instruction':'Complétez: "The report ___ (write) by the team last week."','instruction_en':'Fill in the blank: "The report ___ (write) by the team last week."','reference':'The report was written by the team last week.','hints':['passive voice, past simple']},
        {'type':'spelling','instruction':'Corrigez l\'orthographe: "It is neccessary to check your work."','instruction_en':'Correct the spelling: "It is neccessary to check your work."','reference':'It is necessary to check your work.','hints':['check double consonants']},
        {'type':'writing','instruction':'Écrivez un court paragraphe (3-4 phrases) sur les avantages d\'apprendre une langue étrangère.','instruction_en':'Write a short paragraph (3-4 sentences) on the benefits of learning a foreign language.','reference':'Learning a foreign language opens new opportunities for work and travel. It also helps you understand other cultures better. Moreover, it improves memory and problem-solving skills.','hints':['benefits','opportunities','culture']},
        {'type':'grammar','instruction':'Corrigez: "Although it was raining, but we went out."','instruction_en':'Correct the following sentence: "Although it was raining, but we went out."','reference':'Although it was raining, we went out.','hints':['avoid a redundant connector after "although"']},
        {'type':'grammar','instruction':'Corrigez: "The more you practice, more you improve."','instruction_en':'Correct the following sentence: "The more you practice, more you improve."','reference':'The more you practice, the more you improve.','hints':['correlative comparative structure']},
        {'type':'conjugation','instruction':'Complétez: "If I ___ the answer, I would tell you." (know)','instruction_en':'Fill in the blank: "If I ___ the answer, I would tell you." (know)','reference':'If I knew the answer, I would tell you.','hints':['second conditional verb form']},
        {'type':'conjugation','instruction':'Complétez: "She has ___ here for ten years." (live)','instruction_en':'Fill in the blank: "She has ___ here for ten years." (live)','reference':'She has lived here for ten years.','hints':['past participle for present perfect']},
        {'type':'spelling','instruction':'Corrigez l\'orthographe: "The enviroment needs our protection."','instruction_en':'Correct the spelling: "The enviroment needs our protection."','reference':'The environment needs our protection.','hints':['check for a missing letter']},
        {'type':'spelling','instruction':'Corrigez l\'orthographe: "We recieved an aplication yesterday."','instruction_en':'Correct the spelling: "We recieved an aplication yesterday."','reference':'We received an application yesterday.','hints':['check for missing letters']},
    ],
    'B2': [
        {'type':'spelling','instruction':'Corrigez l\'orthographe: "The goverment annnounced new economic mesures."','instruction_en':'Correct the spelling: "The goverment annnounced new economic mesures."','reference':'The government announced new economic measures.','hints':['check the spelling of these two words']},
        {'type':'writing','instruction':'Écrivez un paragraphe (4-5 phrases) sur les avantages et inconvénients des réseaux sociaux.','instruction_en':'Write a paragraph (4-5 sentences) on the advantages and disadvantages of social media.','reference':'Social media allows people to stay connected across long distances. However, excessive use can negatively affect mental health and productivity. It also raises concerns about privacy and misinformation. Overall, a balanced approach is recommended.','hints':['advantages','disadvantages','balanced']},
        {'type':'translation','instruction':'Traduisez: "Les énergies renouvelables représentent l\'avenir de notre planète."','instruction_en':'Translate into English: "Les énergies renouvelables représentent l\'avenir de notre planète."','instruction_ar':'ترجم إلى الإنجليزية: "Les énergies renouvelables représentent l\'avenir de notre planète."','reference':'Renewable energies represent the future of our planet.','hints':['renewable','represent','future']},
        {'type':'translation','instruction':'Traduisez: "La recherche scientifique a démontré l\'efficacité de cette méthode."','instruction_en':'Translate into English: "La recherche scientifique a démontré l\'efficacité de cette méthode."','reference':'Scientific research has demonstrated the effectiveness of this method.','hints':['demonstrated','effectiveness']},
        {'type':'grammar','instruction':'Corrigez: "If I would have more time, I will study more."','instruction_en':'Correct the following sentence: "If I would have more time, I will study more."','reference':'If I had more time, I would study more.','hints':['second conditional structure']},
        {'type':'grammar','instruction':'Complétez avec le connecteur logique correct: "___ the rain, the match was not cancelled." (despite / because)','instruction_en':'Fill in the correct linking word: "___ the rain, the match was not cancelled." (despite / because)','reference':'Despite the rain, the match was not cancelled.','hints':['concession preposition']},
        {'type':'conjugation','instruction':'Complétez: "___ she had studied harder, she would have passed." (had she / if she)','instruction_en':'Fill in the blank: "___ she had studied harder, she would have passed." (had she / if she)','reference':'Had she studied harder, she would have passed.','hints':['inverted third conditional']},
        {'type':'conjugation','instruction':'Complétez: "It is essential ___ (address) this issue promptly."','instruction_en':'Fill in the blank: "It is essential ___ (address) this issue promptly."','reference':'It is essential to address this issue promptly.','hints':['check the verb form after the adjective']},
        {'type':'spelling','instruction':'Corrigez l\'orthographe: "The seperate rooms were both occupied."','instruction_en':'Correct the spelling: "The seperate rooms were both occupied."','reference':'The separate rooms were both occupied.','hints':['common -ar/-er spelling confusion']},
        {'type':'writing','instruction':'Écrivez un paragraphe (4-5 phrases) exposant votre opinion sur le télétravail.','instruction_en':'Write a paragraph (4-5 sentences) giving your opinion on remote work.','reference':'Remote work offers flexibility and saves commuting time. However, it can reduce collaboration between colleagues. In my opinion, a hybrid model balances these advantages and drawbacks best. Companies should let employees choose what suits them.','hints':['opinion','flexibility','collaboration']},
        {'type':'grammar','instruction':'Corrigez: "I wish I would have more free time."','instruction_en':'Correct the following sentence: "I wish I would have more free time."','reference':'I wish I had more free time.','hints':['"wish" + past simple for a present regret']},
        {'type':'grammar','instruction':'Corrigez: "By the time we arrived, the film already started."','instruction_en':'Correct the following sentence: "By the time we arrived, the film already started."','reference':'By the time we arrived, the film had already started.','hints':['past perfect for an earlier past action']},
        {'type':'conjugation','instruction':'Complétez: "The bridge ___ in the 19th century." (build)','instruction_en':'Fill in the blank: "The bridge ___ in the 19th century." (build)','reference':'The bridge was built in the 19th century.','hints':['passive voice, past simple']},
        {'type':'conjugation','instruction':'Complétez: "I would rather you ___ him yet." (not/tell)','instruction_en':'Fill in the blank: "I would rather you ___ him yet." (not/tell)','reference':'I would rather you didn\'t tell him yet.','hints':['"would rather" + past form']},
        {'type':'spelling','instruction':'Corrigez l\'orthographe: "The two companies signed a joint venure."','instruction_en':'Correct the spelling: "The two companies signed a joint venure."','reference':'The two companies signed a joint venture.','hints':['check the ending of this business term']},
        {'type':'spelling','instruction':'Corrigez l\'orthographe: "Her explanation was quite convincing and coherant."','instruction_en':'Correct the spelling: "Her explanation was quite convincing and coherant."','reference':'Her explanation was quite convincing and coherent.','hints':['common -ent/-ant confusion']},
    ],
    'C1': [
        {'type':'grammar','instruction':'Corrigez: "Despite of the heavy rain, the event proceeded as planned."','instruction_en':'Correct the following sentence: "Despite of the heavy rain, the event proceeded as planned."','reference':'Despite the heavy rain, the event proceeded as planned.','hints':['concession preposition']},
        {'type':'conjugation','instruction':'Complétez: "By the time she arrives, we ___ (finish) the preparations."','instruction_en':'Fill in the blank: "By the time she arrives, we ___ (finish) the preparations."','reference':'By the time she arrives, we will have finished the preparations.','hints':['future perfect tense']},
        {'type':'spelling','instruction':'Corrigez l\'orthographe: "The phenomenom was thoroughly analysed by researchers."','instruction_en':'Correct the spelling: "The phenomenom was thoroughly analysed by researchers."','reference':'The phenomenon was thoroughly analysed by researchers.','hints':['check the word ending']},
        {'type':'writing','instruction':'Rédigez un paragraphe (4-5 phrases) sur les défis de l\'apprentissage d\'une langue à l\'âge adulte.','instruction_en':'Write a paragraph (4-5 sentences) on the challenges of learning a language as an adult.','reference':'Learning a language as an adult presents distinct challenges compared to childhood acquisition. Adults often have less free time to dedicate to consistent practice. Moreover, the fear of making mistakes can hinder spontaneous speaking. Nevertheless, adults benefit from stronger analytical skills and self-discipline.','hints':['challenges','acquisition','analytical skills']},
        {'type':'translation','instruction':'Traduisez: "Il est impératif que nous prenions des mesures immédiates face aux défis climatiques."','instruction_en':'Translate into English: "Il est impératif que nous prenions des mesures immédiates face aux défis climatiques."','instruction_ar':'ترجم إلى الإنجليزية: "Il est impératif que نتخذ إجراءات فورية في مواجهة التحديات المناخية."','reference':'It is imperative that we take immediate action in the face of climate challenges.','hints':['imperative','immediate action','climate challenges']},
        {'type':'translation','instruction':'Traduisez: "La mondialisation a engendré des transformations socio-économiques sans précédent."','instruction_en':'Translate into English: "La mondialisation a engendré des transformations socio-économiques sans précédent."','reference':'Globalization has brought about unprecedented socio-economic transformations.','hints':['brought about','unprecedented','socio-economic']},
        {'type':'grammar','instruction':'Corrigez: "The data is showing a trend which we was not expecting."','instruction_en':'Correct the following sentence: "The data is showing a trend which we was not expecting."','reference':'The data is showing a trend which we were not expecting.','hints':['subject-verb agreement with "we"']},
        {'type':'conjugation','instruction':'Complétez: "___ the setbacks, the project ultimately succeeded." (despite / notwithstanding)','instruction_en':'Fill in the blank: "___ the setbacks, the project ultimately succeeded." (despite / notwithstanding)','reference':'Notwithstanding the setbacks, the project ultimately succeeded.','hints':['formal concession preposition']},
        {'type':'spelling','instruction':'Corrigez l\'orthographe: "The commitee reached a concensus."','instruction_en':'Correct the spelling: "The commitee reached a concensus."','reference':'The committee reached a consensus.','hints':['check consonant doubling','common spelling confusion']},
        {'type':'writing','instruction':'Rédigez un paragraphe argumentatif (5-6 phrases) sur l\'impact de l\'intelligence artificielle sur l\'emploi.','instruction_en':'Write an argumentative paragraph (5-6 sentences) on the impact of artificial intelligence on employment.','reference':'Artificial intelligence is reshaping the labour market at an unprecedented pace. While it automates repetitive tasks, it simultaneously creates demand for new technical skills. Critics argue that displaced workers rarely have access to adequate retraining. Nevertheless, historical evidence suggests that technological revolutions ultimately generate more jobs than they eliminate. Policymakers must therefore prioritise education and reskilling programmes.','hints':['reshaping','automates','retraining']},
        {'type':'grammar','instruction':'Corrigez: "No sooner he had left than the phone rang."','instruction_en':'Correct the following sentence: "No sooner he had left than the phone rang."','reference':'No sooner had he left than the phone rang.','hints':['inversion after "no sooner"']},
        {'type':'grammar','instruction':'Corrigez: "It is high time we ___ a decision." (make)','instruction_en':'Correct the following sentence: "It is high time we ___ a decision." (make)','reference':'It is high time we made a decision.','hints':['"it is high time" + past simple form']},
        {'type':'conjugation','instruction':'Complétez: "Had I ___ about the meeting, I would have attended." (know)','instruction_en':'Fill in the blank: "Had I ___ about the meeting, I would have attended." (know)','reference':'Had I known about the meeting, I would have attended.','hints':['past perfect in inverted third conditional']},
        {'type':'conjugation','instruction':'Complétez: "The proposal ___ unanimously by the board." (reject)','instruction_en':'Fill in the blank: "The proposal ___ unanimously by the board." (reject)','reference':'The proposal was rejected unanimously by the board.','hints':['passive voice, past simple']},
        {'type':'spelling','instruction':'Corrigez l\'orthographe: "The comittee\'s descision was final."','instruction_en':'Correct the spelling: "The comittee\'s descision was final."','reference':'The committee\'s decision was final.','hints':['consonant doubling and vowel order']},
        {'type':'spelling','instruction':'Corrigez l\'orthographe: "Their arguement lacked coherence."','instruction_en':'Correct the spelling: "Their arguement lacked coherence."','reference':'Their argument lacked coherence.','hints':['a silent letter is missing']},
    ],
    'C2': [
        {'type':'grammar','instruction':'Corrigez: "Scarcely she had arrived when the meeting started."','instruction_en':'Correct the following sentence: "Scarcely she had arrived when the meeting started."','reference':'Scarcely had she arrived when the meeting started.','hints':['inversion after the negative adverb "scarcely"']},
        {'type':'conjugation','instruction':'Complétez: "By 2030, renewable sources ___ (become) the dominant form of energy."','instruction_en':'Fill in the blank: "By 2030, renewable sources ___ (become) the dominant form of energy."','reference':'By 2030, renewable sources will have become the dominant form of energy.','hints':['future perfect tense']},
        {'type':'spelling','instruction':'Corrigez l\'orthographe: "The manuscript contained several inconsistancies."','instruction_en':'Correct the spelling: "The manuscript contained several inconsistancies."','reference':'The manuscript contained several inconsistencies.','hints':['check the vowel before -cies']},
        {'type':'writing','instruction':'Rédigez un paragraphe (5-6 phrases) discutant si la créativité artistique humaine peut être authentiquement reproduite par l\'IA.','instruction_en':'Write a paragraph (5-6 sentences) discussing whether human artistic creativity can be authentically replicated by AI.','reference':'Artificial intelligence can generate outputs that superficially resemble human artistic creativity, yet a fundamental distinction persists. Human creativity is deeply entangled with lived experience, emotion, and intentionality, none of which a model genuinely possesses. AI-generated art instead recombines patterns learned from vast datasets without subjective meaning behind the process. Some argue this distinction is philosophically irrelevant if the output is indistinguishable to an observer. Others maintain that authenticity requires a conscious author, not merely a statistical process.','hints':['intentionality','recombines patterns','authenticity']},
        {'type':'translation','instruction':'Traduisez: "L\'essor de l\'intelligence artificielle soulève des questions éthiques fondamentales quant à l\'avenir de l\'humanité."','instruction_en':'Translate into English: "L\'essor de l\'intelligence artificielle soulève des questions éthiques fondamentales quant à l\'avenir de l\'humanité."','instruction_ar':'ترجم إلى الإنجليزية: "إن صعود الذكاء الاصطناعي يثير تساؤلات أخلاقية جوهرية بشأن مستقبل البشرية."','reference':'The rise of artificial intelligence raises fundamental ethical questions regarding the future of humanity.','hints':['rise','raises','fundamental','ethical','regarding']},
        {'type':'translation','instruction':'Traduisez: "La préservation de la biodiversité constitue un enjeu civilisationnel majeur."','instruction_en':'Translate into English: "La préservation de la biodiversité constitue un enjeu civilisationnel majeur."','reference':'The preservation of biodiversity constitutes a major civilizational challenge.','hints':['preservation','constitutes','civilizational challenge']},
        {'type':'grammar','instruction':'Corrigez: "Not only she is talented, but also she works extremely hard."','instruction_en':'Correct the following sentence: "Not only she is talented, but also she works extremely hard."','reference':'Not only is she talented, but she also works extremely hard.','hints':['inversion after negative adverbial']},
        {'type':'conjugation','instruction':'Complétez: "___ have I witnessed such a compelling argument." (never / rarely)','instruction_en':'Fill in the blank: "___ have I witnessed such a compelling argument." (never / rarely)','reference':'Never have I witnessed such a compelling argument.','hints':['inversion for emphasis after a negative adverb']},
        {'type':'spelling','instruction':'Corrigez l\'orthographe: "Their argument was based on an irrelevent assumption."','instruction_en':'Correct the spelling: "Their argument was based on an irrelevent assumption."','reference':'Their argument was based on an irrelevant assumption.','hints':['check the ending vowel']},
        {'type':'writing','instruction':'Rédigez un paragraphe (5-6 phrases) discutant des limites de la traduction automatique face à la traduction humaine.','instruction_en':'Write a paragraph (5-6 sentences) discussing the limitations of machine translation compared with human translation.','reference':'Machine translation has achieved remarkable fluency, yet it frequently fails to capture idiomatic nuance and cultural context. Human translators draw on lived experience to resolve ambiguity that statistical models cannot reliably disambiguate. Furthermore, literary and legal texts demand a sensitivity to register that current systems still lack. Consequently, machine translation is best regarded as a complement to, rather than a replacement for, human expertise.','hints':['idiomatic nuance','disambiguate','complement']},
        {'type':'grammar','instruction':'Corrigez: "If was not for her help, we would have failed."','instruction_en':'Correct the following sentence: "If was not for her help, we would have failed."','reference':'Were it not for her help, we would have failed.','hints':['formal inversion for an unreal conditional']},
        {'type':'grammar','instruction':'Corrigez: "Little did she suspected the outcome."','instruction_en':'Correct the following sentence: "Little did she suspected the outcome."','reference':'Little did she suspect the outcome.','hints':['base form after inverted "little did"']},
        {'type':'conjugation','instruction':'Complétez: "By the time the report is published, the situation ___ dramatically." (change)','instruction_en':'Fill in the blank: "By the time the report is published, the situation ___ dramatically." (change)','reference':'By the time the report is published, the situation will have changed dramatically.','hints':['future perfect for an action completed before a future point']},
        {'type':'conjugation','instruction':'Complétez: "Such ___ her determination that nothing could stop her." (be)','instruction_en':'Fill in the blank: "Such ___ her determination that nothing could stop her." (be)','reference':'Such was her determination that nothing could stop her.','hints':['inversion after "such" for emphasis']},
        {'type':'spelling','instruction':'Corrigez l\'orthographe: "The phenomenom of climate change is undenyable."','instruction_en':'Correct the spelling: "The phenomenom of climate change is undenyable."','reference':'The phenomenon of climate change is undeniable.','hints':['check both word endings carefully']},
        {'type':'spelling','instruction':'Corrigez l\'orthographe: "Her acheivements were widely aknowledged."','instruction_en':'Correct the spelling: "Her acheivements were widely aknowledged."','reference':'Her achievements were widely acknowledged.','hints':['"i before e" exceptions and double consonants']},
    ],
}

class GeminiTeacher:
    def __init__(self, api_key):
        self.client = genai.Client(api_key=api_key)
        # Modèles essayés dans l'ordre ; le premier qui répond est conservé.
        # (gemini-2.5-flash a été retiré de l'API fin 2026.)
        self.models = [m.strip() for m in os.environ.get(
            'TEACHER_MODELS', 'gemini-3.6-flash,gemini-3.5-flash,gemini-3.7-flash,gemini-2.5-flash').split(',') if m.strip()]
        self.model_id = self.models[0]
        print(f"[Teacher] Gemini loaded ✅ (modèles : {self.models})")

    def get_exercise(self, cefr_level, exercise_type='auto', exclude_instruction=None, already_done=None):
        pool = EXERCISES.get(cefr_level, EXERCISES['B1'])
        if exercise_type != 'auto':
            filtered = [e for e in pool if e['type'] == exercise_type]
            pool = filtered if filtered else pool
        if already_done:   # exercices déjà faits par cet apprenant : on en propose d'abord un nouveau
            fresh = [e for e in pool if e['instruction_en'] not in already_done]
            if fresh:
                pool = fresh
        if exclude_instruction and len(pool) > 1:
            narrowed = [e for e in pool if e['instruction'] != exclude_instruction]
            if narrowed:
                pool = narrowed
        ex = random.choice(pool)
        return Exercise(type=ex['type'], instruction=ex['instruction'],
                       instruction_en=ex['instruction_en'],
                       instruction_ar=ex.get('instruction_ar'),
                       reference=ex['reference'], cefr_level=cefr_level,
                       topic='General', hints=ex['hints'])

    def get_feedback(self, exercise, learner_answer, score, xai_explanation):
        prompt = f"""You are an academic English language instructor assessing a {exercise.cefr_level}-level learner.

Exercise category: {exercise.type}
Exercise: {exercise.instruction}
Reference answer: {exercise.reference}
Learner response: "{learner_answer}"
Evaluator score: {score*100:.1f}%
Evaluator analysis (which errors remain / missing meaning): {xai_explanation}
Base your correction on the remaining errors listed above; do not invent other errors.
If the evaluator score is 100% or no error remains, say clearly that the answer is correct and do not suggest any change.
Write correct French with all accents and apostrophes (é, è, à, ç, l', d'). Use plain text only (no asterisks, no markdown).

Provide structured bilingual academic feedback. Return ONLY this JSON:
{{
  "correction": "Detailed correction in French (2-3 sentences max)",
  "explanation": "Brief grammar/vocabulary rule in French (1-2 sentences)",
  "improvement": "One concrete strategy in French",
  "encouragement": "Short academic encouragement in French",
  "next_focus": "One linguistic point to focus on next in French"
}}"""
        try:
            # --- Mesure de latence pour l'article (section Deployment) ---
            t_debut = time.time()
            response, last_err = None, None
            for m in [self.model_id] + [x for x in self.models if x != self.model_id]:
                try:
                    response = self.client.models.generate_content(model=m, contents=prompt)
                    if m != self.model_id:
                        print(f"[Teacher] bascule vers {m}")
                        self.model_id = m
                    break
                except Exception as e:
                    last_err = e
                    print(f"[Teacher] {m} indisponible : {str(e)[:120]}")
            if response is None:
                raise last_err
            t_fin = time.time()
            print(f"[LATENCE GEMINI] {self.model_id} {t_fin - t_debut:.2f} secondes")
            # ---------------------------------------------------------------
            text = response.text.strip()
            json_match = re.search(r'\{.*\}', text, re.DOTALL)
            if json_match:
                data = json.loads(json_match.group(0))
                return Feedback(**data)
        except Exception as e:
            print(f"[Teacher] Error: {e}")
        return self._fallback(score)

    def _fallback(self, score):
        if score >= 0.75:
            return Feedback("Bonne réponse.","Structure correcte.","Enrichissez votre vocabulaire.","Continuez ainsi.","Vocabulaire avancé")
        return Feedback("Réponse insuffisante.","Vérifiez la structure.","Relisez la consigne.","Ne vous découragez pas.","Structure de base")