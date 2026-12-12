#include <fstream>
#include <iostream>
#include <map>
#include <cmath>
#include <cstdlib>
#include <utility>
#include <iomanip>
int main(int argc,char** argv){
    if(argc<5){std::cerr<<"Usage: compare M N reference.solution candidate.solution...\n";return 1;}
    int M=std::atoi(argv[1]),N=std::atoi(argv[2]);
    typedef std::pair<int,int> Key;std::map<Key,double> ref,got;
    for(int f=3;f<argc;++f){
        std::ifstream in(argv[f]);if(!in){std::cerr<<"Cannot open "<<argv[f]<<'\n';return 1;}
        int i,j;double x;std::map<Key,double>& out=f==3?ref:got;
        while(in>>i>>j>>x){
            if(i<1||i>=M||j<1||j>=N||!std::isfinite(x)||!out.insert(std::make_pair(Key(i,j),x)).second){std::cerr<<"Invalid/duplicate sample\n";return 1;}
        }
        if(!in.eof()){std::cerr<<"Malformed solution\n";return 1;}
    }
    size_t expected=size_t(M-1)*(N-1);
    if(ref.size()!=expected||got.size()!=expected){std::cerr<<"Missing nodes "<<ref.size()<<' '<<got.size()<<" expected="<<expected<<'\n';return 1;}
    double e2=0,n2=0,linf=0;
    for(std::map<Key,double>::const_iterator p=ref.begin();p!=ref.end();++p){
        std::map<Key,double>::const_iterator q=got.find(p->first);if(q==got.end())return 1;
        double e=q->second-p->second;e2+=e*e;n2+=p->second*p->second;linf=std::max(linf,std::fabs(e));
    }
    double relative=std::sqrt(e2/std::max(n2,1e-300));bool ok=relative<=1e-6&&linf<=1e-6;
    std::cout<<std::setprecision(12)<<"COMPARE nodes="<<expected<<" relative_L2="<<relative<<" absolute_Linf="<<linf<<" PASS="<<ok<<'\n';
    return ok?0:2;
}
