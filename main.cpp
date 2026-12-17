// POO TP - L2IN | NKWAMBI HONOUR KEBLE
// Air Calculator 3.1 - neural hand landmarks, wave-to-clear and colour-marker fallback.
#include <opencv2/opencv.hpp>
#include <opencv2/dnn.hpp>
#include <filesystem>
#include <algorithm>
#include <chrono>
#include <cmath>
#include <iomanip>
#include <sstream>
#include <string>
#include <vector>
#include <cctype>
#include <cstdio>
#include <climits>

using namespace cv;
using namespace std;

class Calculator {
    string entry="0", op;
    double lhs=0;
    bool fresh=true;
public:
    string history;
    string display() const { return entry; }
    void press(const string& k) {
        if(k=="C"){entry="0";op="";lhs=0;fresh=true;history="";return;}
        if(k.size()==1 && isdigit(static_cast<unsigned char>(k[0]))){
            if(fresh||entry=="0"||entry=="Erreur")entry=k;
            else if(entry.size()<12)entry+=k;
            fresh=false;return;
        }
        if(entry=="Erreur")return;
        double n=stod(entry);
        if(k=="="){
            if(op.empty())return;
            ostringstream expression;
            expression << lhs << " " << op << " " << entry;
            history=expression.str();
            if(op=="/"&&n==0)entry="Erreur";
            else {
                double r=op=="+"?lhs+n:op=="-"?lhs-n:op=="*"?lhs*n:lhs/n;
                ostringstream s;s<<setprecision(10)<<r;entry=s.str();
            }
            op="";fresh=true;
        } else if(k=="+"||k=="-"||k=="*"||k=="/"){
            lhs=n;op=k;fresh=true;history=entry+" "+op;
        }
    }
};

static double clockNow(){
    return chrono::duration<double>(chrono::steady_clock::now().time_since_epoch()).count();
}
static float length(Point2f a){return std::sqrt(a.x*a.x+a.y*a.y);}

class CalibratedHandTracker {
    bool ready_=false, marker_=false, have=false;
    Vec3f sample{0,0,0};
    Point2f filtered{0,0};
    double lastSeen=0;
public:
    // Active zone is shown directly on the mirrored camera image.
    const Rect zone{32,16,416,328};
    const Rect sampleBox{228,168,24,24};
    bool ready() const{return ready_;}
    bool marker() const{return marker_;}
    void mode(bool marker){marker_=marker;ready_=false;have=false;}
    void reset(){ready_=false;have=false;}
    bool calibrate(const Mat& frame, Point p){
        if(frame.empty()||!zone.contains(p))return false;
        Rect patch(p.x-9,p.y-9,18,18);
        patch &= Rect(0,0,frame.cols,frame.rows);
        if(patch.area()<100)return false;
        Mat converted;
        cvtColor(frame(patch),converted,marker_?COLOR_BGR2HSV:COLOR_BGR2YCrCb);
        vector<int> a,b,c;
        for(int y=0;y<converted.rows;y++)for(int x=0;x<converted.cols;x++){
            auto v=converted.at<Vec3b>(y,x);a.push_back(v[0]);b.push_back(v[1]);c.push_back(v[2]);
        }
        auto median=[](vector<int>& v){nth_element(v.begin(),v.begin()+v.size()/2,v.end());return float(v[v.size()/2]);};
        sample=Vec3f(median(a),median(b),median(c));
        if(marker_ && (sample[1]<65||sample[2]<65))return false;
        ready_=true;have=false;lastSeen=0;return true;
    }

    bool update(const Mat& frame, Point2f& result, Mat& mask, vector<Point>& contour, bool& pointing){
        pointing=false;contour.clear();
        if(!ready_||frame.empty())return false;
        Mat crop=frame(zone), converted;
        cvtColor(crop,converted,marker_?COLOR_BGR2HSV:COLOR_BGR2YCrCb);
        if(marker_){
            int h=int(sample[0]),lo=h-12,hi=h+12;
            Scalar lower(max(0,lo),max(55,int(sample[1])-105),max(35,int(sample[2])-120));
            Scalar upper(min(179,hi),255,255);
            inRange(converted,lower,upper,mask);
            if(lo<0||hi>179){
                Mat extra;
                inRange(converted,Scalar(lo<0?180+lo:0,lower[1],lower[2]),Scalar(lo<0?179:hi-180,255,255),extra);
                bitwise_or(mask,extra,mask);
            }
        }else{
            // Use chroma rather than skin lightness; works with calibrated skin tones.
            inRange(converted, Scalar(0,max(0,int(sample[1])-20),max(0,int(sample[2])-20)),
                    Scalar(255,min(255,int(sample[1])+20),min(255,int(sample[2])+20)),mask);
        }
        morphologyEx(mask,mask,MORPH_OPEN,getStructuringElement(MORPH_ELLIPSE,Size(3,3)));
        morphologyEx(mask,mask,MORPH_CLOSE,getStructuringElement(MORPH_ELLIPSE,Size(7,7)));
        vector<vector<Point>> candidates;findContours(mask,candidates,RETR_EXTERNAL,CHAIN_APPROX_SIMPLE);
        double time=clockNow(),bestScore=-1;
        Point2f chosen;bool chosenPointing=false;
        for(const auto& c:candidates){
            double area=contourArea(c);
            Rect bounds=boundingRect(c);
            if(area<(marker_?45:280)||area>(marker_?16000:zone.area()*.65))continue;
            if(!marker_ && (bounds.height<26 || bounds.width<12))continue;
            Moments m=moments(c);
            if(m.m00<=0)continue;
            Point2f center(float(m.m10/m.m00),float(m.m01/m.m00));
            Point2f tip=center;
            if(!marker_){
                // Average the topmost band instead of using a single noisy contour vertex.
                int band=max(3,bounds.height/12),count=0;
                vector<Point> hull;convexHull(c,hull);
                float sumX=0,sumY=0;
                for(const Point& v:hull)if(v.y<=bounds.y+band){sumX+=v.x;sumY+=v.y;count++;}
                if(count)tip=Point2f(sumX/count,sumY/count);
            }
            Point2f point=tip+Point2f(float(zone.x),float(zone.y));
            float distance=have?length(point-filtered):0;
            if(have&&time-lastSeen<.55&&distance>120)continue;
            double score=area/(1.0+distance*.045);
            if(score>bestScore){
                bestScore=score;chosen=point;contour=c;
                // A raised index has a distinct tip above the palm; a fist pauses.
                // The shape check is intentionally permissive to avoid frame-to-frame flicker.
                chosenPointing=marker_ || (center.y-tip.y>max(12.f,bounds.height*.18f));
            }
        }
        if(bestScore<0)return false;
        if(!have||time-lastSeen>.65)filtered=chosen;
        else {
            Point2f delta=chosen-filtered;
            float dist=length(delta);
            // Dead zone suppresses jitter; larger movements remain responsive.
            if(dist>2.5f)filtered+=delta*(dist>30?.38f:.16f);
        }
        have=true;lastSeen=time;result=filtered;pointing=chosenPointing;
        return true;
    }
};

// OpenCV Zoo MediaPipe models (Apache-2.0). Model preprocessing and anchor layout
// adapted from the OpenCV Zoo palm detector and hand pose reference implementations.
class NeuralHandTracker {
    dnn::Net palm, hand;
    bool available_=false, have=false;
    Point2f smooth{}, lastPalm{};
    double last=0;
    vector<Point2f> anchors;
    vector<Point2f> joints_;
    static Mat input(Mat bgr, int size){
        Mat resized, rgb; resize(bgr,resized,Size(size,size)); cvtColor(resized,rgb,COLOR_BGR2RGB);
        rgb.convertTo(rgb,CV_32F,1.0/255.0);
        int dims[]={1,size,size,3};
        return Mat(4,dims,CV_32F,rgb.ptr<float>()).clone();
    }
    static Point2f transformPoint(const Mat& a,Point2f p){
        return Point2f(float(a.at<double>(0,0)*p.x+a.at<double>(0,1)*p.y+a.at<double>(0,2)),
                       float(a.at<double>(1,0)*p.x+a.at<double>(1,1)*p.y+a.at<double>(1,2)));
    }
    static float sigmoid(float x){return 1.f/(1.f+std::exp(-std::clamp(x,-50.f,50.f)));}
public:
    bool load(const string& base){
        try {
            palm=dnn::readNet(base+"/models/palm.onnx");
            hand=dnn::readNet(base+"/models/hand.onnx");
            for(int n:{24,12})for(int y=0;y<n;y++)for(int x=0;x<n;x++)
                for(int i=0;i<(n==24?2:6);i++)anchors.emplace_back((x+.5f)/n,(y+.5f)/n);
            available_=!palm.empty()&&!hand.empty()&&anchors.size()==2016;
        }catch(const cv::Exception& e){fprintf(stderr,"Hand models unavailable: %s\n",e.what());}
        return available_;
    }
    bool ready()const{return available_;}
    bool testHandNetwork(){
        try{
            Mat blank(224,224,CV_8UC3,Scalar(0,0,0));hand.setInput(input(blank,224));
            vector<Mat> out;hand.forward(out,hand.getUnconnectedOutLayersNames());
            return out.size()==4&&out[0].total()==63&&out[1].total()==1;
        }catch(const cv::Exception& e){fprintf(stderr,"%s\n",e.what());return false;}
    }
    void reset(){have=false;joints_.clear();}
    const vector<Point2f>& joints()const{return joints_;}
    bool update(const Mat& frame,Point2f& pointer,bool& pointing){
        pointing=false;joints_.clear();
        if(!available_||frame.empty())return false;
        try{
            const float ratio=192.f/max(frame.cols,frame.rows);
            const int w=int(frame.cols*ratio),h=int(frame.rows*ratio),left=(192-w)/2,top=(192-h)/2;
            Mat small, padded;resize(frame,small,Size(w,h));copyMakeBorder(small,padded,top,192-h-top,left,192-w-left,BORDER_CONSTANT);
            palm.setInput(input(padded,192));vector<Mat> outputs;palm.forward(outputs,palm.getUnconnectedOutLayersNames());
            const Mat *boxes=nullptr,*scores=nullptr;
            for(const auto& m:outputs){if(m.total()==2016*18)boxes=&m;else if(m.total()==2016)scores=&m;}
            if(!boxes||!scores)return false;
            const float* b=boxes->ptr<float>();const float* s=scores->ptr<float>();
            double now=clockNow(); float best=-1;int selected=-1;
            for(int i=0;i<2016;i++){
                float conf=sigmoid(s[i]);if(conf<.65f)continue;
                Point2f c((b[18*i]+anchors[i].x*192-left)/ratio,(b[18*i+1]+anchors[i].y*192-top)/ratio);
                float score=conf;
                if(have&&now-last<.8)score-=min(.25f,length(c-lastPalm)/600.f);
                if(score>best){best=score;selected=i;}
            }
            if(selected<0){if(now-last>.35)have=false;return false;}
            const float* v=b+18*selected;Point2f anchor=anchors[selected]*192.f;
            Point2f center((v[0]+anchor.x-left)/ratio,(v[1]+anchor.y-top)/ratio);
            vector<Point2f> lm;
            for(int k=0;k<7;k++)lm.emplace_back((v[4+2*k]+anchor.x-left)/ratio,(v[5+2*k]+anchor.y-top)/ratio);
            Point2f dir=lm[2]-lm[0];if(length(dir)<6)return false;
            double angle=(CV_PI/2-atan2(-dir.y,dir.x))*180/CV_PI;
            Mat rot=getRotationMatrix2D(center,angle,1);
            float minx=1e6f,miny=1e6f,maxx=-1e6f,maxy=-1e6f;
            for(auto pt:lm){pt=transformPoint(rot,pt);minx=min(minx,pt.x);maxx=max(maxx,pt.x);miny=min(miny,pt.y);maxy=max(maxy,pt.y);}
            float width=maxx-minx,height=maxy-miny,side=max(width,height)*3.f;
            if(side<35||side>1500)return false;
            Point2f cropCenter((minx+maxx)/2,(miny+maxy)/2-.4f*height);
            double scale=224./side;
            rot.at<double>(0,0)*=scale;rot.at<double>(0,1)*=scale;
            rot.at<double>(1,0)*=scale;rot.at<double>(1,1)*=scale;
            rot.at<double>(0,2)=rot.at<double>(0,2)*scale+112-cropCenter.x*scale;
            rot.at<double>(1,2)=rot.at<double>(1,2)*scale+112-cropCenter.y*scale;
            Mat crop;warpAffine(frame,crop,rot,Size(224,224),INTER_LINEAR,BORDER_CONSTANT);
            hand.setInput(input(crop,224));outputs.clear();hand.forward(outputs,hand.getUnconnectedOutLayersNames());
            if(outputs.size()!=4||outputs[0].total()!=63||outputs[1].total()!=1)return false;
            float confidence=outputs[1].ptr<float>()[0];if(!std::isfinite(confidence)||confidence<.65f)return false;
            Mat inv;invertAffineTransform(rot,inv);const float* coords=outputs[0].ptr<float>();
            for(int i=0;i<21;i++){Point2f p=transformPoint(inv,Point2f(coords[3*i],coords[3*i+1]));if(!std::isfinite(p.x)||!std::isfinite(p.y))return false;joints_.push_back(p);}
            float palmSize=length(joints_[9]-joints_[0]);
            if(palmSize<12.f)return false;
            // Index extended relative to its two joints, independent of skin colour.
            pointing=length(joints_[8]-joints_[5])>length(joints_[6]-joints_[5])*1.45f
                && length(joints_[8]-joints_[0])>palmSize*1.15f;
            Point2f tip=joints_[8];
            if(!have||now-last>.5)smooth=tip;
            else {auto delta=tip-smooth;float d=length(delta);if(d>2)smooth+=delta*(d>32?.65f:.28f);}
            have=true;last=now;lastPalm=center;pointer=smooth;return true;
        }catch(const cv::Exception& e){fprintf(stderr,"Hand inference failed: %s\n",e.what());available_=false;return false;}
    }
};

class Dwell {
    int candidate=-1,locked=-1,observations=0;
    double start=0,lastGood=0;
public:
    void reset(){candidate=locked=-1;observations=0;start=lastGood=0;}
    int hover() const{return candidate;}
    int selected() const{return locked;}
    double progress(double t) const{return candidate<0||candidate==locked?0.0:std::clamp((t-start)/.8,0.0,1.0);}
    int update(int key,double t){
        if(key<0){
            if(lastGood>0&&t-lastGood>.32){candidate=-1;locked=-1;}
            return -1;
        }
        lastGood=t;
        if(key!=candidate){candidate=key;start=t;observations=1;if(locked!=key)locked=-1;return -1;}
        ++observations;
        if(locked!=key&&t-start>=.8&&observations>=3){locked=key;return key;}
        return -1;
    }
};


// An intentional clear gesture: open at least three of the four long fingers,
// move the whole palm horizontally, then reverse direction. No dwell key
// may fire during an open-palm gesture.
static bool isOpenPalm(const vector<Point2f>& j){
    if(j.size()!=21)return false;
    float scale=length(j[9]-j[0]);if(scale<12)return false;
    int extended=0;
    for(int b:{5,9,13,17}){
        float span=length(j[b+3]-j[b]);
        float chain=length(j[b+1]-j[b])+length(j[b+2]-j[b+1])+length(j[b+3]-j[b+2]);
        if(chain>1&&span/chain>.76f&&length(j[b+3]-j[0])>length(j[b+1]-j[0])+scale*.10f)extended++;
    }
    return extended>=3;
}
static Point2f palmCenter(const vector<Point2f>& j){
    return (j[0]+j[5]+j[9]+j[13]+j[17])*.2f;
}
class WaveClear {
    bool active=false,locked=false;
    int direction=0,samples=0;
    float origin=0,extreme=0,originY=0,threshold=48;
    double start=0,last=0;
public:
    void reset(){active=locked=false;direction=samples=0;start=last=0;}
    int stage()const{return locked?3:!active?0:direction==0?1:2;}
    bool update(bool open,Point2f center,float scale,double now){
        if(!open){
            if(active&&now-last>.30)reset();
            return false;
        }
        if(active&&now-last>.45)reset();
        last=now;
        if(locked)return false;
        if(!active||now-start>2.5||std::abs(center.y-originY)>80){
            active=true;direction=0;samples=1;origin=extreme=center.x;originY=center.y;
            start=now;threshold=std::clamp(scale*.65f,36.f,72.f);return false;
        }
        ++samples;
        if(direction==0){
            float dx=center.x-origin;
            if(std::abs(dx)>=threshold&&samples>=3){direction=dx>0?1:-1;extreme=center.x;}
            return false;
        }
        if(direction>0)extreme=std::max(extreme,center.x);else extreme=std::min(extreme,center.x);
        if((extreme-center.x)*direction>=threshold&&now-start>=.20&&samples>=5){
            locked=true;return true;
        }
        return false;
    }
};

struct Button{ Rect rect; string label; };
class App{
    Calculator calc; CalibratedHandTracker tracker; NeuralHandTracker neural; Dwell dwell; WaveClear wave;
    bool useAI=false;
    VideoCapture camera; Mat lastFrame;
    vector<Button> keys;
    string status="Calibrez votre main";
    int flash=-1; double flashUntil=0,clearUntil=0;
    bool showMask=false,paused=false;
    static const int W=1040,H=710;
    const Point videoOrigin{20,110};
    void text(Mat& im,const string& s,Point p,double size=.6,Scalar c=Scalar(230,237,246),int thick=1){
        putText(im,s,p,FONT_HERSHEY_SIMPLEX,size,c,thick,LINE_AA);
    }
    void fill(Mat& im,Rect r,Scalar c){rectangle(im,r,c,FILLED);}
    int hit(Point p)const{for(int i=0;i<(int)keys.size();i++)if(keys[i].rect.contains(p))return i;return -1;}
    void press(int k){if(k<0||k>15)return;calc.press(keys[k].label);flash=k;flashUntil=clockNow()+.22;
        if(keys[k].label=="C"){clearUntil=clockNow()+1.6;status="Calcul et historique effaces";}
    }
    void calibrate(Point p){
        if(useAI){neural.reset();dwell.reset();wave.reset();paused=false;status="Suivi intelligent actif - levez l index";return;}
        if(tracker.calibrate(lastFrame,p)){
            dwell.reset();paused=false;status=tracker.marker()?"Marqueur calibre":"Main calibree";
        }else status="Calibration impossible : recouvrez le carre";
    }
    void setMode(bool marker){tracker.mode(marker);useAI=!marker&&neural.ready();neural.reset();dwell.reset();wave.reset();paused=false;status=useAI?"Detection automatique - levez l index":marker?"Placez un objet colore sur le carre":"Placez votre paume sur le carre";}
    static void mouse(int event,int x,int y,int,void* context){
        if(event!=EVENT_LBUTTONDOWN)return;
        auto& self=*static_cast<App*>(context);
        if(x>=20&&x<170&&y>=528&&y<569){self.calibrate(Point(240,180));return;}
        if(x>=180&&x<329&&y>=528&&y<569){self.setMode(!self.tracker.marker());return;}
        if(x>=340&&x<500&&y>=528&&y<569){self.paused=!self.paused;self.dwell.reset();self.wave.reset();return;}
        // Click the sample point on the webcam to recalibrate immediately.
        Point p=Point(x,y)-self.videoOrigin;
        if(self.tracker.zone.contains(p)){self.calibrate(p);return;}
        self.press(self.hit(Point(x,y)));
    }
    int zoneKey(Point2f p){
        auto z=tracker.zone;
        float x=(p.x-z.x)/z.width*4,y=(p.y-z.y)/z.height*4;
        if(x<0||x>=4||y<0||y>=4)return -1;
        int row=min(3,int(y)),col=min(3,int(x)),previous=dwell.hover();
        // Hysteresis: a few pixels of overlap prevent boundary flicker.
        if(previous>=0){
            int oldR=previous/4,oldC=previous%4;
            if(x>=oldC-.14f&&x<oldC+1.14f&&y>=oldR-.14f&&y<oldR+1.14f)return previous;
        }
        return row*4+col;
    }
public:
    void run(const string& base){
        useAI=neural.load(base);if(useAI)status="Detection automatique - levez l index";
        string win="Air Calculator 3.1";
        namedWindow(win,WINDOW_NORMAL|WINDOW_KEEPRATIO);
        resizeWindow(win,1000,683);
        setMouseCallback(win,mouse,this);
        #ifdef _WIN32
        camera.open(0,CAP_DSHOW);
        if(!camera.isOpened())camera.open(0);
        #else
        camera.open(0);
        #endif
        if(camera.isOpened()){camera.set(CAP_PROP_FRAME_WIDTH,640);camera.set(CAP_PROP_FRAME_HEIGHT,480);}
        vector<string> labels={"7","8","9","/","4","5","6","*","1","2","3","-","C","0","=","+"};
        for(int i=0;i<16;i++)keys.push_back({Rect(530+(i%4)*119,208+(i/4)*94,108,82),labels[i]});

        while(true){
            Mat ui(H,W,CV_8UC3,Scalar(35,26,19));
            text(ui,"AIR CALCULATOR 3.1",{20,39},1.05,Scalar(244,249,255),2);
            text(ui,"POO TP - L2IN | NKWAMBI HONOUR KEBLE",{20,69},.62,Scalar(177,203,219));
            text(ui,useAI?"MODE MAIN INTELLIGENT":tracker.marker()?"MODE MARQUEUR":"MODE MAIN COULEUR",{20,101},.58,Scalar(100,230,165),1);
            text(ui,"CALCULATRICE",{530,101},.58,Scalar(177,203,219));
            double t=clockNow();
            Mat frame,mask;Point2f pointer;vector<Point> contour;bool pointing=false,tracked=false,openPalm=false;
            if(camera.isOpened()&&camera.read(frame)&&!frame.empty()){
                flip(frame,frame,1);resize(frame,frame,Size(480,360));lastFrame=frame.clone();
                if(!paused){
                    if(useAI){tracked=neural.update(frame,pointer,pointing);if(!neural.ready()){setMode(true);status="Mode marqueur de secours";}}
                    else tracked=tracker.update(frame,pointer,mask,contour,pointing);
                }
                if(useAI&&tracked){
                    const auto& j=neural.joints();
                    if(j.size()==21){for(int base:{1,5,9,13,17}){line(frame,j[0],j[base],Scalar(80,210,120),2,LINE_AA);for(int k=base;k<base+3;k++)line(frame,j[k],j[k+1],Scalar(80,210,120),2,LINE_AA);}for(auto pt:j)circle(frame,pt,3,Scalar(220,245,255),FILLED,LINE_AA);}
                }
                // Open-palm movement never produces a digit; it is reserved for clearing.
                if(useAI&&tracked&&!paused){
                    const auto& j=neural.joints();
                    openPalm=isOpenPalm(j);
                    if(openPalm){
                        dwell.reset();
                        if(wave.update(true,palmCenter(j),length(j[9]-j[0]),t))press(12);
                    }else wave.update(false,Point2f(),0,t);
                }else wave.update(false,Point2f(),0,t);
                // Draw a visible 4x4 control grid directly over the webcam.
                Rect zone=tracker.zone;
                if(!contour.empty()){vector<vector<Point>> cs{contour};drawContours(frame,cs,0,Scalar(80,220,110),2,LINE_AA,noArray(),INT_MAX,zone.tl());}
                int key=(tracked&&pointing&&!paused&&!openPalm)?zoneKey(pointer):-1;
                int fired=dwell.update(key,t);
                if(fired>=0){press(fired);status="Touche "+keys[fired].label+" selectionnee";}
                for(int i=0;i<16;i++){
                    Rect g(zone.x+(i%4)*zone.width/4,zone.y+(i/4)*zone.height/4,zone.width/4,zone.height/4);
                    if(i==dwell.hover())rectangle(frame,g,Scalar(50,235,120),3);
                    else rectangle(frame,g,Scalar(235,235,235),1);
                    text(frame,keys[i].label,g.tl()+Point(5,16),.5,Scalar(255,255,255),1);
                }
                if(!useAI&&!tracker.ready()){
                    rectangle(frame,tracker.sampleBox,Scalar(0,240,255),3);
                    text(frame,"CALIBRATION",{208,155},.55,Scalar(0,240,255),2);
                }
                if(tracked&&!openPalm){circle(frame,pointer,7,pointing?Scalar(80,245,150):Scalar(50,190,255),2,LINE_AA);circle(frame,pointer,2,Scalar(255,255,255),-1);}
                if(openPalm){
                    rectangle(frame,Rect(40,292,400,48),Scalar(35,30,20),FILLED);
                    text(frame,wave.stage()==3?"EFFACE !":wave.stage()==2?"Revenez dans l autre sens":"Paume ouverte : bougez lateralement",{49,323},.55,Scalar(90,245,180),2);
                }
                if(showMask&&!mask.empty()){Mat debug; cvtColor(mask,debug,COLOR_GRAY2BGR);debug.copyTo(frame(zone));}
                frame.copyTo(ui(Rect(videoOrigin.x,videoOrigin.y,480,360)));
            }else{fill(ui,Rect(videoOrigin.x,videoOrigin.y,480,360),Scalar(50,45,40));text(ui,"CAMERA INDISPONIBLE",{50,250},.78);text(ui,"Souris et clavier disponibles",{50,290},.62);dwell.update(-1,t);wave.update(false,Point2f(),0,t);}
            text(ui,paused?"PAUSE":(!useAI&&!tracker.ready())?"CALIBRATION REQUISE":tracked?(openPalm?"PAUME OUVERTE - EFFACER":pointing?"CURSEUR ACTIF":"GESTE EN PAUSE"):"CHERCHE LA MAIN",{20,499},.66,Scalar(100,230,165),2);
            fill(ui,Rect(20,528,150,41),Scalar(81,145,53));text(ui,"CALIBRER [S]",{29,554},.52);
            fill(ui,Rect(180,528,149,41),Scalar(104,75,55));text(ui,"MODE [M]",{191,554},.56);
            fill(ui,Rect(340,528,160,41),Scalar(104,75,55));text(ui,paused?"REPRENDRE [P]":"PAUSE [P]",{350,554},.52);
            text(ui,useAI?"1. Levez uniquement votre index.":tracker.marker()?"1. Objet colore sur le carre; appuyez S.":"1. Paume sur le carre jaune; appuyez S.",{20,594},.55);
            text(ui,"2. Visez une touche et tenez 0,8 s.",{20,620},.55);
            text(ui,"3. Changez de case pour continuer.",{20,646},.55);
            text(ui,status.substr(0,53),{20,687},.50,Scalar(160,195,213));
            fill(ui,Rect(530,110,465,86),Scalar(66,50,35));
            text(ui,calc.history.empty()?"HISTORIQUE VIDE":calc.history.substr(0,35),{546,135},.53,Scalar(173,195,211));
            text(ui,calc.display(),{546,179},1.0,Scalar(246,252,255),2);
            for(int i=0;i<16;i++){
                const auto& key=keys[i];
                Scalar c= i==flash&&t<flashUntil?Scalar(87,202,100): i==dwell.hover()?Scalar(75,145,73):i%4==3?Scalar(115,81,48):Scalar(79,61,43);
                fill(ui,key.rect,c);
                text(ui,key.label,key.rect.tl()+Point(43,52),1.12,Scalar(255,255,255),2);
                if(i==dwell.hover()){
                    rectangle(ui,key.rect,Scalar(95,235,155),2);
                    int bar=int(key.rect.width*dwell.progress(t));
                    if(bar>0)fill(ui,Rect(key.rect.x,key.rect.y+key.rect.height-6,bar,6),Scalar(95,235,155));
                }
            }
            fill(ui,Rect(530,584,465,80),t<clearUntil?Scalar(58,128,54):Scalar(68,50,35));
            text(ui,t<clearUntil?"CALCUL ET HISTORIQUE EFFACES":useAI?"EFFACER : PAUME OUVERTE":"EFFACER : TOUCHE C",{546,608},.56,Scalar(230,245,255),2);
            text(ui,useAI?"Bougez gauche-droite puis revenez.":"Utilisez la touche C pour effacer.",{546,632},.53);
            text(ui,"Ou appuyez C au clavier / sur la grille.",{546,652},.46,Scalar(182,211,226));
            text(ui,"Q / Echap : quitter  |  P : pause  |  M : mode",{530,687},.47);
            imshow(win,ui);
            int k=waitKey(16);
            if(k==27||k=='q'||getWindowProperty(win,WND_PROP_VISIBLE)<1)break;
            if(k=='s'||k=='S')calibrate(Point(240,180));
            else if(k=='m'||k=='M')setMode(!tracker.marker());
            else if(k=='p'||k=='P'){paused=!paused;dwell.reset();wave.reset();}
            else if(k=='v'||k=='V')showMask=!showMask;
            else if(k=='c'||k=='C'){press(12);dwell.reset();wave.reset();}
            else if(k>='0'&&k<='9')calc.press(string(1,char(k)));
            else if(k=='+'||k=='-'||k=='*'||k=='/'||k=='='||k=='C'||k=='c'||k==13)calc.press(k==13?"=":k=='c'?"C":string(1,char(k)));
        }
        destroyAllWindows();
    }
};

int main(int argc,char** argv){
    if(argc>1&&string(argv[1])=="--self-test"){
        struct Case{const char*a;const char*op;const char*b;const char*expected;};
        Case tests[]={{"3","+","2","5"},{"7","-","9","-2"},{"8","*","4","32"},{"9","/","2","4.5"},{"1","/","0","Erreur"}};
        for(auto test:tests){Calculator c;c.press(test.a);c.press(test.op);c.press(test.b);c.press("=");if(c.display()!=test.expected)return 2;}
        Dwell d;if(d.update(4,1)!=-1||d.update(4,1.4)!=-1||d.update(4,1.81)!=4||d.update(4,3)!=-1)return 3;
        if(d.update(5,3.1)!=-1||d.update(5,3.5)!=-1||d.update(5,4)!=5)return 4;
        CalibratedHandTracker tracker; tracker.mode(true);
        Mat demo(360,480,CV_8UC3,Scalar(17,32,45));rectangle(demo,Rect(224,164,32,32),Scalar(10,235,230),FILLED);
        if(!tracker.calibrate(demo,Point(240,180)))return 5;
        Mat mask;vector<Point> contour;Point2f point;bool pointing=false;
        if(!tracker.update(demo,point,mask,contour,pointing)||!pointing||length(point-Point2f(240,180))>8)return 6;
        Calculator clearTest;clearTest.press("7");clearTest.press("+");clearTest.press("2");clearTest.press("=");clearTest.press("C");if(clearTest.display()!="0"||!clearTest.history.empty())return 10;
        vector<Point2f> palmTest(21,Point2f(240,240));
        for(int finger=0;finger<4;finger++){int b=5+4*finger;float x=206+22.f*finger;for(int k=0;k<4;k++)palmTest[b+k]=Point2f(x,180-23.f*k);}
        if(!isOpenPalm(palmTest))return 14;
        for(int b:{9,13,17})palmTest[b+3]=palmTest[b];
        if(isOpenPalm(palmTest))return 15;
        WaveClear wc;
        for(int i=0;i<5;i++)if(wc.update(false,Point2f(100+i*30,150),60,10+i*.1))return 11;
        if(wc.update(true,{100,150},60,20)||wc.update(true,{120,150},60,20.1)||wc.update(true,{160,150},60,20.2)||wc.update(true,{185,150},60,20.3)||!wc.update(true,{130,150},60,20.4)||wc.update(true,{90,150},60,20.5))return 12;
        wc.reset();for(int i=0;i<6;i++)if(wc.update(true,Point2f(100+i*20,150),60,30+i*.1))return 13;
        puts("Air Calculator: arithmetic, history clear, dwell, marker and wave gesture tests passed.");return 0;
    }
    if(argc>1&&string(argv[1])=="--model-test"){
        NeuralHandTracker n;auto base=std::filesystem::absolute(argv[0]).parent_path().string();
        if(!n.load(base)||!n.testHandNetwork())return 8;
        Mat blank(360,480,CV_8UC3,Scalar(30,30,30));Point2f pt;bool pointing=false;
        if(n.update(blank,pt,pointing)||!n.ready())return 9;
        puts("Neural palm inference: blank frame rejected.");return 0;
    }
    try{App app;auto base=std::filesystem::absolute(argv[0]).parent_path().string();app.run(base);}
    catch(const exception& e){fprintf(stderr,"%s\n",e.what());return 1;}
    return 0;
}
