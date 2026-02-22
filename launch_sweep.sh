#!/bin/bash
cd /home/juke/git/AI-CoScientist/data/박마리아-enigma/MBBN
python3 run_best_recipe_search.py > sweep_realistic.log 2>&1 &
echo $!
