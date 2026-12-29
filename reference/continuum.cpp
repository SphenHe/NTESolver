// 原题专用：连续位置和三维方向，不读取求解器配置或历史文件。
// 输出：区域名、事件数、估计值、绝对标准误差。漏率按单位 z 长度计。
#include <cmath>
#include <cstdio>
#include <random>
struct Direction { double u,v,w; };
int main(){
    std::mt19937_64 rng(20261227);
    auto rand01=[&](){return std::generate_canonical<double,53>(rng);};
    auto sphere=[&](){
        double z=2*rand01()-1, t=6.283185307179586*rand01(), r=sqrt(1-z*z);
        return Direction{r*cos(t),r*sin(t),z};
    };
    constexpr int N=20000000;
    int escape=0, box=0, cell=0;
    for(int i=0;i<N;i++){
        double x=25*rand01(),y=25+25*rand01();
        auto d=sphere();
        for(;;){
            double s=-log1p(-rand01())/.25;
            x+=s*d.u; y+=s*d.v;
            if(x<=0 || y<=0 || x>=100 || y>=100){++escape;break;}
            if(rand01()<.4){
                if(x<25 && y>=25 && y<50) ++box;
                if(x>=12.5 && x<15 && y>=37.5 && y<40) ++cell;
                break;
            }
            // 相对各向同性的 P₂ 条件密度上界是 1 + 1/5 + 1/12。
            for(;;){
                auto b=sphere(); double t=d.u*b.u+d.v*b.v+d.w*b.w;
                if(rand01()*(1+.2+1./12)<1+.2*t+(3*t*t-1)/24){d=b;break;}
            }
        }
    }
    auto report=[](const char* name,int hits,double scale){
        double p=double(hits)/N;
        printf("%s %d %.12g %.12g\n",name,hits,p*scale,sqrt(p*(1-p)/(N-1))*scale);
    };
    report("leak",escape,6.25e16);
    // 吸收计数估计区域平均通量：Q × 吸收概率 / (Σa × 区域面积)。
    report("source",box,6.25e16/(.1*625));
    report("cell",cell,6.25e16/(.1*6.25));
}
