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
using namespace cv; using namespace std;
class Calculator {
 string entry="0", op; double lhs=0; bool fresh=true;
public: string history;
 string display() const {return entry;}
 void press(string k){if(k=="C"){entry="0";op="";fresh=true;history="";return;} if(k.size()==1 && isdigit(k[0])){if(fresh||entry=="0"||entry=="Erreur")entry=k;else if(entry.size()<12)entry+=k;fresh=false;return;} if(entry=="Erreur")return; double n=stod(entry); if(k=="="){if(op.empty())return; history=to_string(lhs)+" "+op+" "+entry; if(op=="/"&&n==0){entry="Erreur";}else{double r=op=="+"?lhs+n:op=="-"?lhs-n:op=="*"?lhs*n:lhs/n;ostringstream s;s<<setprecision(10)<<r;entry=s.str();}op="";fresh=true;}else{lhs=n;op=k;fresh=true;history=entry+" "+op;}}
};
struct Key {Rect r;string label;};
class App {Calculator calc; vector<Key> keys; VideoCapture cam; Mat background; Point cursor{-1,-1}; int hover=-1, locked=-1; double since=0; bool tracking=false; int stable=0; Point smooth; static double now(){return chrono::duration<double>(chrono::steady_clock::now().time_since_epoch()).count();}
 static void txt(Mat& m,string s,Point p,double scale=.65,Scalar c=Scalar(235,240,245),int thick=1){putText(m,s,p,FONT_HERSHEY_SIMPLEX,scale,c,thick,LINE_AA);}
 int hit(Point p){for(int i=0;i<(int)keys.size();i++)if(keys[i].r.contains(p))return i;return -1;}
 static void mouse(int e,int x,int y,int,void* data){auto& a=*static_cast<App*>(data);if(e==EVENT_LBUTTONDOWN){int i=a.hit({x,y});if(i>=0)a.calc.press(a.keys[i].label);}}
public: void run(){string win="Air Calculator";namedWindow(win,WINDOW_NORMAL|WINDOW_KEEPRATIO);resizeWindow(win,1000,650);setMouseCallback(win,mouse,this);cam.open(0); vector<string> labels={"7","8","9","/","4","5","6","*","1","2","3","-","C","0","=","+"};for(int i=0;i<16;i++)keys.push_back({Rect(530+i%4*110,205+i/4*91,100,80),labels[i]});while(true){Mat ui(650,1000,CV_8UC3,Scalar(35,25,18));txt(ui,"AIR CALCULATOR",{25,36},1.05,Scalar(230,240,250),2);txt(ui,"POO TP - L2IN | NKWAMBI HONOUR KEBLE",{25,65},.65);Mat frame;tracking=false;if(cam.isOpened()&&cam.read(frame)&&!frame.empty()){flip(frame,frame,1);resize(frame,frame,Size(480,360));Mat hsv,mask;cvtColor(frame,hsv,COLOR_BGR2HSV);inRange(hsv,Scalar(0,30,45),Scalar(25,220,255),mask);Mat m2;inRange(hsv,Scalar(165,30,45),Scalar(179,220,255),m2);mask|=m2; morphologyEx(mask,mask,MORPH_OPEN,getStructuringElement(MORPH_ELLIPSE,Size(5,5)));morphologyEx(mask,mask,MORPH_CLOSE,getStructuringElement(MORPH_ELLIPSE,Size(9,9)));vector<vector<Point>> cs;findContours(mask,cs,RETR_EXTERNAL,CHAIN_APPROX_SIMPLE);if(!cs.empty()){auto it=max_element(cs.begin(),cs.end(),[](auto&a,auto&b){return contourArea(a)<contourArea(b);});Rect b=boundingRect(*it);if(contourArea(*it)>1200&&b.height>65){Point tip=*min_element(it->begin(),it->end(),[](Point a,Point b){return a.y<b.y;});auto mm=moments(*it);Point center(mm.m10/mm.m00,mm.m01/mm.m00);vector<int> hull;convexHull(*it,hull,false,false);int gaps=0;if(hull.size()>3&&it->size()>4){vector<Vec4i> defects;try{convexityDefects(*it,hull,defects);for(auto d:defects){Point a=(*it)[d[0]],z=(*it)[d[1]],f=(*it)[d[2]];double den=norm(a-f)*norm(z-f);if(den>0&&d[3]/256.0>15&&(a-f).dot(z-f)/den>0&&f.y<center.y+20)gaps++;}}catch(const cv::Exception&) {}}tracking=gaps==0&&center.y-tip.y>35&&b.height>b.width*1.15;drawContours(frame,cs,int(it-cs.begin()),Scalar(80,220,100),2);circle(frame,tip,7,Scalar(80,220,100),-1);if(tracking){Point mapped(530+int(tip.x*440.0/480),205+int(tip.y*364.0/360));smooth=stable?Point((smooth.x*3+mapped.x)/4,(smooth.y*3+mapped.y)/4):mapped;stable++;cursor=smooth;}}}frame.copyTo(ui(Rect(20,95,480,360)));}else txt(ui,"Camera indisponible - souris active",{25,180},.65);if(!tracking){stable=0;hover=-1;locked=-1;}int h=tracking&&stable>4?hit(cursor):-1;double t=now();if(h!=hover){hover=h;since=t;if(h!=locked)locked=-1;}if(h>=0&&h!=locked&&t-since>=.85){calc.press(keys[h].label);locked=h;}rectangle(ui,Rect(530,95,430,95),Scalar(65,49,35),FILLED);txt(ui,calc.history.substr(0,35),{545,120},.48);txt(ui,calc.display(),{545,170},1.2,Scalar(230,245,245),2);for(int i=0;i<16;i++){auto k=keys[i];rectangle(ui,k.r,i==hover?Scalar(90,155,70):Scalar(85,65,48),FILLED);txt(ui,k.label,k.r.tl()+Point(38,51),1.1,Scalar(255,255,255),2);if(i==hover&&i!=locked)rectangle(ui,Rect(k.r.x,k.r.y+k.r.height-5,int(k.r.width*min(1.0,(t-since)/.85)),5),Scalar(80,240,140),FILLED);}if(tracking)circle(ui,cursor,9,Scalar(80,240,140),2);txt(ui,tracking?"INDEX DETECTE":"EN ATTENTE DU GESTE",{25,485},.7,Scalar(100,220,150));txt(ui,"Main seule, fond uni, lumiere diffuse.",{25,520},.53);txt(ui,"Pointer et maintenir 0.85 s pour valider.",{25,548},.53);txt(ui,"Deux doigts / poing : pause. Souris : secours.",{25,576},.49);txt(ui,"Q / ESC : quitter",{25,615},.55);imshow(win,ui);int k=waitKey(15);if(k==27||k=='q'||getWindowProperty(win,WND_PROP_VISIBLE)<1)break;if(k>='0'&&k<='9')calc.press(string(1,char(k)));else if(k=='+'||k=='-'||k=='*'||k=='/'||k=='='||k=='C'||k=='c'||k==13)calc.press(k==13?"=":k=='c'?"C":string(1,char(k)));}destroyAllWindows();}};
// Automated arithmetic smoke test, requiring no webcam or GUI.
int main(int argc, char** argv){
 if(argc>1 && std::string(argv[1])=="--self-test"){
   struct Test { const char* a; const char* op; const char* b; const char* expected; };
   Test tests[]={{"3","+","2","5"},{"7","-","9","-2"},{"8","*","4","32"},{"9","/","2","4.5"},{"1","/","0","Erreur"}};
   for(auto test: tests){Calculator c;c.press(test.a);c.press(test.op);c.press(test.b);c.press("=");if(c.display()!=test.expected)return 2;}
   std::puts("Air Calculator: arithmetic self-test passed.");
   return 0;
 }
 try{App a;a.run();}catch(const exception& e){fprintf(stderr,"%s\n",e.what());return 1;}return 0;}
