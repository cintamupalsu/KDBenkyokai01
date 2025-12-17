winget install --id Git.Git -e 
git clone https://github.com/cintamupalsu/Kao.git
py -3.10 -m venv p310
python.exe -m pip install --upgrade pip
pip install numpy==1.26.4  
pip install openCV-python==4.12.0.88 --no-deps
pip install pillow==11.3.0
pip install cmake
pip install --upgrade pip wheel
pip install font\dlib-19.22.99-cp310-cp310-win_amd64.whl
pip install face-recognition==1.2.3