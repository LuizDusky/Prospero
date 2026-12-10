#pragma once
#include <algorithm>
#include <cstddef>
#include <limits>
#include <sstream>
#include <string>
#include <string_view>
#include <unordered_map>
#include <vector>

namespace Libs::Graphics::ShaderRecompiler::Msl {
struct StructuredLocalDecl {std::string name,text;};
// The generated structured body is not arbitrary MSL. Localize only a
// variable whose FIRST reference is an unconditional, complete standalone
// assignment, and whose remaining references lie within that lexical block.
// No expression is moved, duplicated, reordered or evaluated differently.
// A loop-carried/phi value read before its assignment or used after exiting
// the defining scope stays function-scoped. Reject unrecognized syntax.
inline size_t ScopeStructuredValues(std::string& code,const std::vector<StructuredLocalDecl>& declarations,std::ostringstream& globals) {
    constexpr size_t none=std::numeric_limits<size_t>::max();
    struct Use {size_t first=none,last=0,scope=none;bool safe=false;};
    struct Scope {size_t end=none;};
    std::vector<Scope> scopes(1);std::vector<size_t> stack{0};
    std::unordered_map<std::string_view,size_t> ids;ids.reserve(declarations.size());
    for(size_t i=0;i<declarations.size();++i)ids.emplace(declarations[i].name,i);
    std::vector<Use> uses(declarations.size());
    const std::string_view source(code);
    auto ident=[](char c){return (c>='a'&&c<='z')||(c>='A'&&c<='Z')||(c>='0'&&c<='9')||c=='_';};
    auto space=[](char c){return c==' '||c=='\t'||c=='\n'||c=='\r';};
    bool valid=true;
    for(size_t p=0;p<source.size();) {
        const auto c=source[p];
        if(c=='/'&&p+1<source.size()&&source[p+1]=='/'){const auto n=source.find('\n',p);p=n==source.npos?source.size():n;continue;}
        if(c=='"'||c=='\''||c=='#'||(c=='/'&&p+1<source.size()&&source[p+1]=='*')){valid=false;break;}
        if(c=='{'){stack.push_back(scopes.size());scopes.emplace_back();}
        if(c=='}'){if(stack.size()==1){valid=false;break;}scopes[stack.back()].end=p;stack.pop_back();}
        if(!ident(c)){++p;continue;}
        const auto first=p++;while(p<source.size()&&ident(source[p]))++p;
        if(c!='v')continue;const auto word=source.substr(first,p-first);const auto it=ids.find(word);if(it==ids.end())continue;
        auto& u=uses[it->second];u.last=first;if(u.first!=none)continue;
        u.first=first;u.scope=stack.back();
        // Only exact emitter-style assignments, not phi temporaries,
        // compound writes, inline branches, ternaries or single-line ifs.
        const auto line=source.rfind('\n',first),semi=source.find(';',p),nl=source.find('\n',p);
        if(line==source.npos || first!=line+3 || source.substr(line+1,2)!="\t\t" || source.substr(p,3)!=" = " || semi==source.npos || (nl!=source.npos&&semi>nl))continue;
        size_t prev=line;while(prev && space(source[prev-1]))--prev;
        if(prev && source[prev-1]!=';' && source[prev-1]!='{' && source[prev-1]!='}')continue;
        // Ensure a simple assignment, with no nested control constructs,
        // and no reference to its old value in the initializer.
        bool safe=true;
        for(size_t q=p+3;q<semi;){
            if(source[q]=='{'||source[q]=='}'||source[q]=='#'){safe=false;break;}
            if(!ident(source[q])){++q;continue;}
            const auto a=q++;while(q<semi&&ident(source[q]))++q;
            if(source.substr(a,q-a)==word){safe=false;break;}
        }
        u.safe=safe;
    }
    if(stack.size()!=1)valid=false;
    scopes[0].end=source.size();
    struct Insert {size_t at;std::string type;};std::vector<Insert> inserts;
    for(size_t i=0;i<declarations.size();++i){
        const auto& d=declarations[i];const auto& u=uses[i];
        if(valid && u.safe && u.scope<scopes.size() && u.last<scopes[u.scope].end){
            const auto split=d.text.find(' ',1);
            if(d.text.size()>1 && d.text[0]=='\t' && split!=std::string::npos && d.text.compare(split+1,d.name.size(),d.name)==0){inserts.push_back({u.first,d.text.substr(1,split)});continue;}
        }
        globals<<d.text;
    }
    // Linear reconstruction avoids O(number of locals * shader bytes).
    std::sort(inserts.begin(),inserts.end(),[](const auto& a,const auto& b){return a.at<b.at;});
    if(!inserts.empty()){
        std::string result;result.reserve(code.size()+inserts.size()*6);size_t at=0;
        for(const auto& i:inserts){result.append(code,at,i.at-at);result+=i.type;at=i.at;}
        result.append(code,at,std::string::npos);code=std::move(result);
    }
    return inserts.size();
}
} // namespace Libs::Graphics::ShaderRecompiler::Msl
