"""Project 2: the English stemmer. The stems come from the package snowballstemmer 3.2.1, run on these words once."""

import importlib
import unittest

stemmer = importlib.import_module("projects.02-hybrid-search.stemmer")

# One line per step of the algorithm, each word next to its stem.
STEMS = {
    "whole words": "skis ski skies sky sky sky only onli early earli gently gentl idly idl ugly ugli singly singl "
    "news news howe howe atlas atlas cosmos cosmos bias bias andes andes",
    "short or with digits": "at at by by co2 co2 1990s 1990s 2nd 2nd",
    "plurals": "cries cri ties tie died die glasses glass virus virus grass grass gaps gap gas gas this this",
    "eed": "agreed agre agreedly agre feed feed exceed exceed succeed succeed proceeding proceed",
    "ed and ing": "warmed warm supposedly suppos sing sing dying die playing play evening evening outing outing "
    "inning inning rated rate enabled enabl sized size adding add egged egg planned plan falling fall hoping hope "
    "filing file snowing snow boxed box pasted paste toyed toy incentived incentiv dyed dy",
    "y": "cry cri say say enjoyment enjoy",
    "step 2": "conditional condit valency valenc hesitancy hesit probably probabl presently present organizer organiz "
    "stabilization stabil relational relat formation format operator oper formality formal totally total "
    "hopefulness hope famously famous callousness callous decisiveness decis sensitivity sensit possibility possibl "
    "nimbly nimbl geologist geolog geology geolog pedagogi pedagogi hopefully hope carelessly careless quickly quick "
    "friendly friend hotly hot yearly year "
    "publicly public namely name strongly strong highly high warmly warm mainly main nearly near deeply deepli",
    "step 3": "rational ration operational oper formalize formal duplicate duplic electricity electr electrical electr "
    "hopeful hope goodness good formative format negative negat demonstrative demonstr",
    "step 4": "revival reviv allowance allow inference infer airliner airlin gyroscopic gyroscop adjustable adjust "
    "defensible defens irritant irrit replacement replac adjustment adjust dependent depend activate activ "
    "angularity angular homologous homolog effective effect adoption adopt expansion expans opinion opinion",
    "step 5": "probate probat rate rate cease ceas controll control roll roll fulfill fulfil paste paste",
    "prefixes": "generate generat general general university universiti universe univers organic organic "
    "international internat interval interval arsenic arsenic emergency emergenc lateral lateral "
    "community communiti communism communism past past",
}


class StemTest(unittest.TestCase):
    def test_stems_of_the_reference(self) -> None:
        for step, text in STEMS.items():
            words = text.split()
            for word, stem in zip(words[::2], words[1::2], strict=True):
                with self.subTest(step, word=word):
                    self.assertEqual(stemmer.stem(word), stem)


if __name__ == "__main__":
    unittest.main()
