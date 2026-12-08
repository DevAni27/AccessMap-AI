# Photo model training data

Images: train 7962, validation 2303, test 1459 (637 background photos with nothing to find; 1158 duplicates removed; 24001 skipped to balance classes).

| Class | train boxes | validation boxes | test boxes |
|---|---|---|---|
| ramp | 1004 | 177 | 99 |
| stairs | 2252 | 1020 | 617 |
| handrail | 1624 | 465 | 233 |
| lift | 476 | 160 | 156 |
| escalator | 1182 | 335 | 174 |
| wheelchair_symbol | 846 | 233 | 94 |
| accessible_parking_sign | 525 | 145 | 73 |
| door | 1804 | 667 | 318 |

## Sources

| Dataset | Licence | Photos used | Classes used | Classes dropped |
|---|---|---|---|---|
| [barrierfree__accessibility-object-detection-lrrth](https://universe.roboflow.com/barrierfree/accessibility-object-detection-lrrth) | CC BY 4.0 | 2313 | accessibility_symbol -> wheelchair_symbol, doors -> door, elevator -> lift, ramps -> ramp, stairs -> stairs | person, pit_hole |
| [bekhzod-olimov__disabled-sign-detection](https://universe.roboflow.com/bekhzod-olimov/disabled-sign-detection) | CC BY 4.0 | 739 | disabled_parking -> accessible_parking_sign | apart_parking, blackbox, etc, highpass, navigator |
| [c112156211__-ognxn](https://universe.roboflow.com/c112156211/-ognxn) | CC BY 4.0 | 3 | ramp -> ramp, wheelchair_sign -> wheelchair_symbol | tactile_paving |
| [doordetection-sy0au__door-stairs-chairs-toiletdetection](https://universe.roboflow.com/doordetection-sy0au/door-stairs-chairs-toiletdetection) | CC BY 4.0 | 2495 | Door -> door, Stairs -> stairs | 1, 2, Chair, Toilet |
| [escalator-dataset__escalator-data](https://universe.roboflow.com/escalator-dataset/escalator-data) | CC BY 4.0 | 1312 | Steps -> escalator | Ground, Handrail |
| [finalproject-kqqyh__elevator_door_validate](https://universe.roboflow.com/finalproject-kqqyh/elevator_door_validate) | CC BY 4.0 | 94 | elevator_door -> lift, elevator_door_open -> lift | - |
| [freerjoseph-yahoo-co-uk__door---stair-detection](https://universe.roboflow.com/freerjoseph-yahoo-co-uk/door---stair-detection) | CC BY 4.0 | 376 | downstair -> stairs, upstair -> stairs | 0, 1, 2, 3 |
| [indoor5__final-indoor](https://universe.roboflow.com/indoor5/final-indoor) | CC BY 4.0 | 1499 | Handrail -> handrail | - |
| [itlabroom__stairs-handrail-detector](https://universe.roboflow.com/itlabroom/stairs-handrail-detector) | CC BY 4.0 | 308 | downstairs -> stairs, handrail -> handrail, upstairs -> stairs | - |
| [md-rafi-islam__staircasedetection](https://universe.roboflow.com/md-rafi-islam/staircasedetection) | CC BY 4.0 | 358 | stair -> stairs | - |
| [peiqi-liu__ramp-ietjs](https://universe.roboflow.com/peiqi-liu/ramp-ietjs) | CC BY 4.0 | 676 | ramp -> ramp | - |
| [practicalai-junur__entrance-accessibility-2](https://universe.roboflow.com/practicalai-junur/entrance-accessibility-2) | CC BY 4.0 | 183 | entrance -> door, stair -> stairs, step -> stairs | - |
| [projectscomputervison__stairs-detection-u8xtl](https://universe.roboflow.com/projectscomputervison/stairs-detection-u8xtl) | CC BY 4.0 | 625 | downstairs -> stairs, upstairs -> stairs | - |
| [projectsidewalk__curbramp](https://universe.roboflow.com/projectsidewalk/curbramp) | CC BY 4.0 | 64 | curb-ramp -> ramp | sidewalk |
| [robofest__slope-and-ramp-detection](https://universe.roboflow.com/robofest/slope-and-ramp-detection) | CC BY 4.0 | 65 | Stairs -> stairs | Chair, Human, Pole, Slope-, object |
| [sovar-sfwov__accessibility-barriers](https://universe.roboflow.com/sovar-sfwov/accessibility-barriers) | CC BY 4.0 | 0 | none | 0, 1 |
| [testworkspace-pzhbu__disabilities](https://universe.roboflow.com/testworkspace-pzhbu/disabilities) | CC BY 4.0 | 168 | disability_sign -> wheelchair_symbol, ramp -> ramp, stairs -> stairs | - |
| [visuallyimpairedenvironment__etec-env-tfgac](https://universe.roboflow.com/visuallyimpairedenvironment/etec-env-tfgac) | CC BY 4.0 | 221 | door -> door, stairs -> stairs | exit |
| [yolov5-mq5nd__stair-elevator](https://universe.roboflow.com/yolov5-mq5nd/stair-elevator) | CC BY 4.0 | 225 | elevator -> lift, staircase -> stairs | - |

## Download log

- barrierfree/accessibility-object-detection-lrrth: already downloaded
- practicalai-junur/entrance-accessibility-2: already downloaded
- sovar-sfwov/accessibility-barriers: already downloaded
- ranggas-workspace-avveg/accessibility_detection: SKIPPED, no useful classes in ['walker', 'child', 'push_wheelchair', 'walking_frame', 'crutches', 'person', 'person_crutch', 'wheelchair']
- testworkspace-pzhbu/disabilities: already downloaded
- c112156211/-ognxn: already downloaded
- itlabroom/stairs-handrail-detector: already downloaded
- itlabroom/handrail-ofama: SKIPPED, no published version
- yolov5-mq5nd/stair-elevator: already downloaded
- smart-cane-part-2/elevator-kaxc1: SKIPPED, no published version
- finalproject-kqqyh/elevator_door_validate: already downloaded
- escalator-dataset/escalator-data: already downloaded
- doordetection-sy0au/door-stairs-chairs-toiletdetection: already downloaded
- freerjoseph-yahoo-co-uk/door---stair-detection: already downloaded
- md-rafi-islam/staircasedetection: already downloaded
- projectscomputervison/stairs-detection-u8xtl: already downloaded
- bekhzod-olimov/disabled-sign-detection: already downloaded
- disabled-parking-sign/disabled-parking-sign-k66on: SKIPPED, cannot read it (RuntimeError: HTTP 404; RoboflowError: {"error":{"message":"Unsupported get request. Workspace with ID \"disabled-parking-sign\" does not exist or cannot be loaded due to missing permissions.","statu)
- test-rljih/apd-symbols: SKIPPED, no useful classes in ['at', 'nat']
- i-see-the-sign/i-see-the-sign-part-icons: SKIPPED, a classification project
- visuallyimpairedenvironment/etec-env-tfgac: already downloaded
- indoor5/final-indoor: already downloaded
- msc-ai/ramp-detection-0ljkj: SKIPPED, no useful classes in ['airplane', 'engine', 'personnel']
- ramp-5cb74/ramp-ync8p: SKIPPED, no useful classes in ['0']
- yolo-cquvr/rampver2-h649r: SKIPPED, cannot read it (RuntimeError: HTTP 404; RoboflowError: {"error":{"message":"Unsupported request. `GET /yolo-cquvr/rampver2-h649r` does not exist or cannot be loaded due to missing permissions.","type":"GraphMethodEx)
- peiqi-liu/ramp-ietjs: downloaded v21 (468 images; useful: ramp)
- robofest/slope-and-ramp-detection: downloaded v2 (1073 images; useful: stairs)
- projectsidewalk/curbramp: downloaded v2 (64 images; useful: ramp)
