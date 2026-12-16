// POO TP - L2IN | NKWAMBI HONOUR KEBLE
// Air Calculator 2.0 - calibrated vision and stable dwell selection.
#include <opencv2/opencv.hpp>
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
        if(k=="C"){entry="0";op="";fresh=true;history="";return;}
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
    const Rect zone{204,12,264,336};
    const Rect sampleBox{324,168,24,24};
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

class Dwell {
    int candidate=-1,locked=-1;
    double start=0,lastGood=0;
public:
    void reset(){candidate=locked=-1;start=lastGood=0;}
    int hover() const{return candidate;}
    int selected() const{return locked;}
    double progress(double t) const{return candidate<0||candidate==locked?0.0:std::clamp((t-start)/.8,0.0,1.0);}
    int update(int key,double t){
        if(key<0){
            if(lastGood>0&&t-lastGood>.32){candidate=-1;locked=-1;}
            return -1;
        }
        lastGood=t;
        if(key!=candidate){candidate=key;start=t;if(locked!=key)locked=-1;return -1;}
        if(locked!=key&&t-start>=.8){locked=key;return key;}
        return -1;
    }
};

struct Button{ Rect rect; string label; };
class App{
    Calculator calc; CalibratedHandTracker tracker; Dwell dwell;
    VideoCapture camera; Mat lastFrame;
    vector<Button> keys;
    string status="Calibrez votre main";
    int flash=-1; double flashUntil=0;
    bool showMask=false,paused=false;
    static const int W=1040,H=660;
    const Point videoOrigin{20,110};
    void text(Mat& im,const string& s,Point p,double size=.6,Scalar c=Scalar(230,237,246),int thick=1){
        putText(im,s,p,FONT_HERSHEY_SIMPLEX,size,c,thick,LINE_AA);
    }
    void fill(Mat& im,Rect r,Scalar c){rectangle(im,r,c,FILLED);}
    int hit(Point p)const{for(int i=0;i<(int)keys.size();i++)if(keys[i].rect.contains(p))return i;return -1;}
    void press(int k){if(k<0||k>15)return;calc.press(keys[k].label);flash=k;flashUntil=clockNow()+.22;}
    void calibrate(Point p){
        if(tracker.calibrate(lastFrame,p)){
            dwell.reset();paused=false;status=tracker.marker()?"Marqueur calibre":"Main calibree";
        }else status="Calibration impossible : recouvrez le carre";
    }
    void setMode(bool marker){tracker.mode(marker);dwell.reset();paused=false;status=marker?"Placez un objet colore sur le carre":"Placez votre paume sur le carre";}
    static void mouse(int event,int x,int y,int,void* context){
        if(event!=EVENT_LBUTTONDOWN)return;
        auto& self=*static_cast<App*>(context);
        if(x>=20&&x<170&&y>=528&&y<569){self.calibrate(Point(336,180));return;}
        if(x>=180&&x<329&&y>=528&&y<569){self.setMode(!self.tracker.marker());return;}
        if(x>=340&&x<500&&y>=528&&y<569){self.paused=!self.paused;self.dwell.reset();return;}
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
    void run(){
        string win="Air Calculator 2.0";
        namedWindow(win,WINDOW_NORMAL|WINDOW_KEEPRATIO);
        resizeWindow(win,1000,635);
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
            text(ui,"AIR CALCULATOR 2.0",{20,39},1.05,Scalar(244,249,255),2);
            text(ui,"POO TP - L2IN | NKWAMBI HONOUR KEBLE",{20,69},.62,Scalar(177,203,219));
            text(ui,tracker.marker()?"MODE MARQUEUR":"MODE MAIN",{20,101},.58,Scalar(100,230,165),1);
            text(ui,"CALCULATRICE",{530,101},.58,Scalar(177,203,219));
            double t=clockNow();
            Mat frame,mask;Point2f pointer;vector<Point> contour;bool pointing=false,tracked=false;
            if(camera.isOpened()&&camera.read(frame)&&!frame.empty()){
                flip(frame,frame,1);resize(frame,frame,Size(480,360));lastFrame=frame.clone();
                if(!paused)tracked=tracker.update(frame,pointer,mask,contour,pointing);
                // Draw a visible 4x4 control grid directly over the webcam.
                Rect zone=tracker.zone;
                if(!contour.empty()){vector<vector<Point>> cs{contour};drawContours(frame,cs,0,Scalar(80,220,110),2,LINE_AA,noArray(),INT_MAX,zone.tl());}
                int key=(tracked&&pointing&&!paused)?zoneKey(pointer):-1;
                int fired=dwell.update(key,t);
                if(fired>=0){press(fired);status="Touche "+keys[fired].label+" selectionnee";}
                for(int i=0;i<16;i++){
                    Rect g(zone.x+(i%4)*zone.width/4,zone.y+(i/4)*zone.height/4,zone.width/4,zone.height/4);
                    if(i==dwell.hover())rectangle(frame,g,Scalar(50,235,120),3);
                    else rectangle(frame,g,Scalar(235,235,235),1);
                    text(frame,keys[i].label,g.tl()+Point(5,16),.5,Scalar(255,255,255),1);
                }
                if(!tracker.ready()){
                    rectangle(frame,tracker.sampleBox,Scalar(0,240,255),3);
                    text(frame,"CALIBRATION",{208,155},.55,Scalar(0,240,255),2);
                }
                if(tracked){circle(frame,pointer,7,pointing?Scalar(80,245,150):Scalar(50,190,255),2,LINE_AA);circle(frame,pointer,2,Scalar(255,255,255),-1);}
                if(showMask&&!mask.empty()){Mat debug; cvtColor(mask,debug,COLOR_GRAY2BGR);debug.copyTo(frame(zone));}
                frame.copyTo(ui(Rect(videoOrigin.x,videoOrigin.y,480,360)));
            }else{fill(ui,Rect(videoOrigin.x,videoOrigin.y,480,360),Scalar(50,45,40));text(ui,"CAMERA INDISPONIBLE",{50,250},.78);text(ui,"Souris et clavier disponibles",{50,290},.62);dwell.update(-1,t);}
            text(ui,paused?"PAUSE":!tracker.ready()?"CALIBRATION REQUISE":tracked?(pointing?"CURSEUR ACTIF":"GESTE EN PAUSE"):"CHERCHE LA MAIN",{20,499},.66,Scalar(100,230,165),2);
            fill(ui,Rect(20,528,150,41),Scalar(81,145,53));text(ui,"CALIBRER [S]",{29,554},.52);
            fill(ui,Rect(180,528,149,41),Scalar(104,75,55));text(ui,"MODE [M]",{191,554},.56);
            fill(ui,Rect(340,528,160,41),Scalar(104,75,55));text(ui,paused?"REPRENDRE [P]":"PAUSE [P]",{350,554},.52);
            text(ui,tracker.marker()?"Objet colore vif sur le carre; cliquez S.":"Paume sur le carre jaune; appuyez S.",{20,594},.53);
            text(ui,"Index leve : viser une case pendant 0,8 s.",{20,619},.51);
            text(ui,status.substr(0,53),{20,646},.49,Scalar(160,195,213));
            fill(ui,Rect(530,110,465,86),Scalar(66,50,35));
            text(ui,calc.history.substr(0,35),{546,135},.53,Scalar(173,195,211));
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
            text(ui,"Sortie : Q ou Echap | Clavier : 0-9 + - * /",{530,616},.49);
            text(ui,"Maintenir 0,8 s pour valider un chiffre.",{530,641},.5,Scalar(162,195,213));
            imshow(win,ui);
            int k=waitKey(16);
            if(k==27||k=='q'||getWindowProperty(win,WND_PROP_VISIBLE)<1)break;
            if(k=='s'||k=='S')calibrate(Point(336,180));
            else if(k=='m'||k=='M')setMode(!tracker.marker());
            else if(k=='p'||k=='P'){paused=!paused;dwell.reset();}
            else if(k=='v'||k=='V')showMask=!showMask;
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
        if(d.update(5,3.1)!=-1||d.update(5,4)!=5)return 4;
        CalibratedHandTracker tracker; tracker.mode(true);
        Mat demo(360,480,CV_8UC3,Scalar(17,32,45));rectangle(demo,Rect(320,164,32,32),Scalar(10,235,230),FILLED);
        if(!tracker.calibrate(demo,Point(336,180)))return 5;
        Mat mask;vector<Point> contour;Point2f point;bool pointing=false;
        if(!tracker.update(demo,point,mask,contour,pointing)||!pointing||length(point-Point2f(336,180))>8)return 6;
        puts("Air Calculator: arithmetic, dwell and synthetic marker tests passed.");return 0;
    }
    try{App app;app.run();}
    catch(const exception& e){fprintf(stderr,"%s\n",e.what());return 1;}
    return 0;
}
