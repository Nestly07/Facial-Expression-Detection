import os
import cv2 as cv
from deepface import DeepFace

#load haar cascade face detector
face_classifier=cv.CascadeClassifier()
face_classifier.load(cv.samples.findFile("haarcascade_frontalface_default.xml"))

#start webcam
cap = cv.VideoCapture(0)
while True:
    isTrue,frame=cap.read()
    if not isTrue:
        break

    #convert to grayscale
    frame_gray=cv.cvtColor(frame,cv.COLOR_BGR2GRAY)
    #detect faces
    faces=face_classifier.detectMultiScale(frame_gray,scaleFactor=1.1,minNeighbors=5,minSize=(30,30))
    try:
        #emotion detecting
        response=DeepFace.analyze(frame,actions=['emotion'],enforce_detection=False)

        #deepface returns list
        if isinstance(response,list):
            response=response[0]
        dominant_emotion=response['dominant_emotion']

    except Exception as e:
        print(e)
        dominant_emotion="UNKNOWN"
        
    #draw rectangle around face
    for (x,y,w,h) in faces:
        cv.rectangle(frame,(x,y),(x+w,y+h),(0,255,0),thickness=2)
        #text for emotion
        cv.putText(frame,dominant_emotion,(x,y-10),cv.FONT_HERSHEY_SIMPLEX,0.9,(0,255,0),2)

    #show output
    cv.imshow("Emotion Detector",frame)

    #to exit
    if cv.waitKey(1) & 0XFF==ord('q'):
        break

#release
cap.release()  #turn off webcam
cv.destroyAllWindows()  #closes opencv window