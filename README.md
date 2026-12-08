# CAD vs Real Image: Part Presence Check

Dhruv Kumar - VizExperts AI Developer Intern assignment.

## Setup
    
    pip install -r requirements.txt

## Run
Put the CAD render, mask, JSON and real photos in `data/`, then:

    python part_checker.py --cad data/FG_00.png --mask data/Mask_00_00.bmp \
        --parts data/0000.json --real data/BG_00.png --out outputs

Outputs per real photo: `<name>_result.jpg` (highlighted panel) and `<name>_report.json`.
