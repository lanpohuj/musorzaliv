import unittest
from pipeline import source_acoustics as ac


class MusicBoundary(unittest.TestCase):
    def test_independent_anchors_and_music_and_vocal_drop_are_all_required(self):
        reading = dict(left="running",right="today",onset=1.2,following=4.1,lo=2.,hi=4.,
                       zip_words=[("running",1.21),("today",4.2)],ctc=[("running",1.26),("today",4.21)],
                       mix=-12.,vocals=-38.,before=-16.,music=.72,cloud="Running today.")
        self.assertTrue(ac.music_boundary(**reading))
        for changes in [dict(vocals=-15.),dict(music=0),dict(zip_words=[]),dict(ctc=[]),
                        dict(ctc=[("running",1.2),("no",2.2),("today",4.1)]),
                        dict(cloud="Running twice today."),dict(cloud="")]:
            self.assertFalse(ac.music_boundary(**{**reading,**changes}))

    def test_final_music_cannot_hide_another_word(self):
        reading = dict(left="running",right=None,onset=1.2,following=None,lo=2.,hi=3.,
                       zip_words=[("running",1.2)],ctc=[("running",1.25)],
                       mix=-12.,vocals=-32.,before=-16.,music=.7,cloud="Running.")
        self.assertTrue(ac.music_boundary(**reading))
        self.assertFalse(ac.music_boundary(**dict(reading,cloud="Running now.")))
